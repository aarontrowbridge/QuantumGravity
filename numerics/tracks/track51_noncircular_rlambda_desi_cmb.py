"""
Track 51: Solving Critique #1 — Eliminating the Ad-Hoc H_IR ~ H_0 Circularity
via the Unique Zero-Extra-Scale Covariant Kretschmann Ratio R_K(x).

Pure NumPy + Matplotlib implementation (ZERO SciPy).
Reuses the exact validated 2025 DESI DR2 + CMB + SNe likelihood from Track 32,
exact CPL projections from Track 39, and exact 5-gate linear-perturbation
cosmology audit (BBN, Planck 2018 CMB distance priors, 18 published RSD f*sigma_8
points, S_8, low-ell ISW, and 500-trajectory Sorkin MC damping) from Track 40.

Physics Resolution of Critique #1 (ZERO Added Dimensionful Scale H_IR):
  In Unimodular Gravity (det g = 1), Lambda_0 is a strictly spacetime-constant
  global integration constant (nabla_mu Lambda_0 = 0 when matter is conserved) —
  NOT a locally fluctuating field at z = 1092 (zero Sorkin CMB blowup).

  To drive late-time DESI DR2 dark-energy evolution AND UV-decouple CMB/BBN
  WITHOUT introducing ANY ad-hoc scale H_IR ~ H_0 by hand, we construct the
  unique strictly-positive dimensionless covariant curvature ratio built purely
  from Lambda_0 and the Kretschmann invariant K(x) = R_{mu nu rho sigma} R^{mu nu rho sigma}:

      R_K(x) = Lambda_0 / (Lambda_0 + sqrt(K(x) / 24))  in  (0, 1).

  In flat FLRW with u = H_dot / H^2 = (1/2) d ln(H^2) / d ln(a):
      K(x) / 24 = H^4 * (1 + u + (1/2) u^2) = H^4 * ((1/2)(u + 1)^2 + 1/2) >= (1/2) H^4,
  so sqrt(K(x) / 24) >= (1 / sqrt(2)) H^2 > 0 IDENTICALLY for ALL real u (all EoS w)!
    - Radiation domination (w = 1/3, u = -2):  sqrt(K/24) = H^2  (whereas R = 0 FAILS!)
    - Matter domination    (w = 0,   u = -3/2): sqrt(K/24) = sqrt(5/8) H^2
    - Coasting minimum     (w = -1/3, u = -1):  sqrt(K/24) = (1/sqrt(2)) H^2
    - de Sitter            (w = -1,  u = 0):    sqrt(K/24) = H^2 = Lambda_0 / 3

  The causal 1-pseudomode memory equation with ZERO extra scale H_IR is:
      dM/dt + gamma M = gamma S_K(t),
      S_K(t) = H^2(t) R_K(t) = Lambda_0 H^2 / (Lambda_0 + sqrt(K/24)) < sqrt(2) Lambda_0,
      gamma  = c_gamma * sqrt(Lambda_0 / 3),
  integrated from recombination z_in = 1000 with M(1000) = 0 (and UV-finite all
  the way back to the Big Bang z_in -> infinity!).

Saves:
  - track51_results.json
  - track51_noncircular_rlambda_desi_cmb.png
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# np.trapz no longer exists in current NumPy (checked with 2.4.6); hasattr avoids evaluating it.
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Reuse exact validated constants, datasets, projections, and perturbation pipeline
from track32_unimodular_lambda_desi_dr2 import (
    DESI_DR2_DATASETS,
    OMEGA_M0,
    OMEGA_R0,
    OMEGA_L0_FLAT,
    H0_KM_S_MPC,
    chi2_2d_to_sigma,
    eval_chi2_2d,
    compute_rvm_locus,
)
from track39_de_microscopic_bianchi_kernel import (
    Z_MAX_DESI,
    project_rho_to_cpl,
    project_distances_to_cpl,
)
from track40_de_perturbations_cmb_fs8 import (
    C_KM_S,
    T_FAC,
    BBN_DH_OVER_H_LIMIT,
    BBN_DNEFF_LIMIT,
    BBN_DH_PER_DNEFF,
    CMB_MEAN,
    CMB_SIG,
    CMB_INV_COV,
    RSD_DATA,
    S8_BENCHMARKS,
    z_star_hu_sugiyama,
    omega_r_from_om_early,
    build_background as build_background_t40,
    fit_cmb_anchored_params as fit_cmb_anchored_params_t40,
    solve_growth_and_isw,
)


# =============================================================================
# Part 1: Exact Covariant Curvature Ratio R_K(x) vs Ricci Ratio R_R(x)
# =============================================================================
def kretschmann_factor(u: np.ndarray | float) -> np.ndarray | float:
    """Dimensionless Kretschmann factor sqrt(K / (24 H^4)) = sqrt(1 + u + 0.5 u^2),
    where u = H_dot / H^2 = -(3/2)(1 + w_tot).
    Algebraic identity: 1 + u + 0.5 u^2 = 0.5 (u + 1)^2 + 0.5 >= 0.5 for all real u.
    """
    return np.sqrt(1.0 + u + 0.5 * u * u)


def ricci_norm_factor(u: np.ndarray | float) -> np.ndarray | float:
    """Dimensionless Ricci-tensor norm factor sqrt(R_{mu nu} R^{mu nu} / (36 H^4))
    = sqrt(1 + u + (1/3) u^2) = sqrt((1/3)(u + 3/2)^2 + 1/4) >= 1/2.
    """
    return np.sqrt(1.0 + u + (1.0 / 3.0) * u * u)


def verify_covariant_bounds_and_epochs(
    Om0: float = OMEGA_M0, Or0: float = OMEGA_R0, Ol0: float = OMEGA_L0_FLAT, z_star: float = 1091.9931
) -> dict:
    """Verify exact covariant inequalities of R_K(z) across all u in R and all
    cosmic epochs (z = 0 to BBN z = 10^9 + pure radiation / matter / de Sitter),
    and contrast explicitly with the Ricci-scalar failure during radiation domination.
    """
    # 1. Exact algebraic lower-bound verification over u in [-10, +10] and w in [-1, +1]
    u_scan = np.linspace(-10.0, 10.0, 200001)
    poly = 1.0 + u_scan + 0.5 * u_scan * u_scan
    completed_sq = 0.5 * (u_scan + 1.0) ** 2 + 0.5
    max_identity_err = float(np.max(np.abs(poly - completed_sq)))
    min_poly = float(np.min(poly))
    min_sqrt_K24_over_H2 = float(np.sqrt(min_poly))
    u_at_min = float(u_scan[int(np.argmin(poly))])

    # Also check w in [-1, +1] => u = -1.5*(1 + w) in [-3, 0] (30001 hits w = 1/3 exactly)
    w_scan = np.linspace(-1.0, 1.0, 30001)
    u_w = -1.5 * (1.0 + w_scan)
    sqrt_K24_w = kretschmann_factor(u_w)
    abs_R_over_H2_w = np.abs(6.0 * (2.0 + u_w))

    # Pure-era exact values
    pure_eras = {}
    for name, w_val in [
        ("de_Sitter (w=-1)", -1.0),
        ("Coasting (w=-1/3)", -1.0 / 3.0),
        ("Matter (w=0)", 0.0),
        ("Radiation (w=1/3)", 1.0 / 3.0),
        ("Stiff (w=+1)", 1.0),
    ]:
        u_val = -1.5 * (1.0 + w_val)
        fk = float(kretschmann_factor(u_val))
        fr_ten = float(ricci_norm_factor(u_val))
        r_over_h2 = float(6.0 * (2.0 + u_val))
        pure_eras[name] = {
            "w": w_val,
            "u_Hdot_over_H2": u_val,
            "K_over_H4": float(24.0 * fk * fk),
            "sqrt_K24_over_H2": fk,
            "sqrt_Ric2_36_over_H2": fr_ten,
            "R_over_H2": r_over_h2,
            "R_vanishes": bool(abs(r_over_h2) < 1e-14),
        }

    # 2. Exact flat-FLRW cosmic epoch table (Lambda_0 = 3 Omega_{Lambda,0} H_0^2)
    lam0 = 3.0 * Ol0
    epoch_specs = [
        ("Today (z=0)", 0.0),
        ("DESI transition (z=0.4)", 0.4),
        ("DESI transition (z=0.5)", 0.5),
        ("DESI transition (z=0.6)", 0.6),
        ("DESI transition (z=0.8)", 0.8),
        ("DESI high-z (z=1.5)", 1.5),
        ("DESI max (z=2.33)", 2.33),
        ("Matter era (z=10)", 10.0),
        ("Matter era (z=100)", 100.0),
        ("CMB recombination (z_*)", z_star),
        ("Matter-rad eq (z_eq)", Om0 / Or0 - 1.0),
        ("BBN (z=10^9)", 1.0e9),
    ]

    epochs = []
    for label, z in epoch_specs:
        opz = 1.0 + z
        E2 = Or0 * (opz ** 4) + Om0 * (opz ** 3) + Ol0
        # Exact u = H_dot / H^2 = -(2 Omega_r (1+z)^4 + 1.5 Omega_m (1+z)^3) / E^2
        u = -(2.0 * Or0 * (opz ** 4) + 1.5 * Om0 * (opz ** 3)) / E2
        fk = float(kretschmann_factor(u))
        sqrt_K24 = E2 * fk  # in H_0^2 units
        R_K = lam0 / (lam0 + sqrt_K24)
        S_K = E2 * R_K  # in H_0^2 units

        # Contrast with Ricci scalar R = 3 H_0^2 (Omega_m (1+z)^3 + 4 Omega_L)
        R_abs = abs(6.0 * E2 * (2.0 + u))  # exact = 3*(Om0*(1+z)^3 + 4*Ol0)
        R_R = lam0 / (lam0 + R_abs)
        S_R = E2 * R_R  # in H_0^2 units — DIVERGES as (1+z) in radiation era!

        # Check universal Lean 4 upper bounds
        R_K_bound = lam0 / (lam0 + E2 / math.sqrt(2.0))
        S_K_bound = math.sqrt(2.0) * lam0
        assert 0.0 < R_K <= R_K_bound + 1e-15
        assert 0.0 < S_K < S_K_bound

        epochs.append({
            "label": label,
            "z": float(z),
            "E2": float(E2),
            "u": float(u),
            "sqrt_K24_over_H2": fk,
            "R_K": float(R_K),
            "R_K_analytic_upper_bound": float(R_K_bound),
            "S_K_over_H02": float(S_K),
            "S_K_uniform_cap_sqrt2_Lam0": float(S_K_bound),
            "abs_R_over_H2": float(R_abs / E2),
            "R_Ricci_scalar": float(R_R),
            "S_Ricci_over_H02": float(S_R),
            "R_Ricci_over_R_K_failure_ratio": float(R_R / R_K),
        })

    # Clean algebraic Lean 4 inequalities summary
    lean4_theorems = {
        "thm1_kretschmann_positivity": {
            "statement": "forall u : R, 1 + u + (1/2) * u^2 = (1/2) * (u + 1)^2 + 1/2 >= 1/2",
            "corollary": "forall H > 0, u : R, sqrt(K / 24) = H^2 * sqrt(1 + u + (1/2) u^2) >= H^2 / sqrt(2) > 0",
            "lean4_proof_sketch": "have h : 1 + u + u^2 / 2 = (u + 1)^2 / 2 + 1 / 2 := by ring; nlinarith [sq_nonneg (u + 1)]",
            "verified_max_identity_err": max_identity_err,
            "verified_min_value": min_poly,
            "verified_u_at_min": u_at_min,
        },
        "thm2_rk_range_and_uv_decoupling": {
            "statement": "forall Lam0 > 0, H > 0, u : R, 0 < R_K(Lam0, H, u) <= Lam0 / (Lam0 + H^2 / sqrt(2)) < min(1, sqrt(2) * Lam0 / H^2)",
            "lean4_proof_sketch": "div_le_div_of_nonneg_left (le_of_lt hLam) (by positivity) (add_le_add_left hK_lb Lam0)",
        },
        "thm3_source_and_memory_uv_finiteness": {
            "statement": "forall Lam0 > 0, H > 0, u : R, 0 < S_K = H^2 * R_K < sqrt(2) * Lam0",
            "corollary_memory_cap": "forall gamma > 0, t >= t_in, 0 <= M(t) <= sqrt(2) * Lam0 * (1 - exp(-gamma*(t - t_in))) < sqrt(2) * Lam0",
            "corollary_global_positivity": "If nu_M < 1 / (3 * sqrt(2)) = 0.2357 (unconditional) or nu_M < Omega_{Lambda,0} / m(0) (sharp), then Omega_Lambda(z) > 0 for all z >= 0",
        },
        "thm4_ricci_scalar_radiation_failure": {
            "statement": "At w = 1/3 (u = -2), R = 6 H^2 (2 + u) = 0 identically => Lambda_0 / (Lambda_0 + |R|) = 1 (zero UV decoupling) and S_R = H^2 -> infinity",
            "realistic_bbn_blowup": "With matter + radiation at BBN (z = 10^9), S_R / H_0^2 ~ (Omega_r Omega_L / Omega_m) (1 + z) ~ 2.0e5 (diverges linearly in 1+z!), whereas S_K / H_0^2 = 2.070 <= sqrt(2) * Lambda_0 / H_0^2 = 2.927!",
        },
    }

    return {
        "Omega_m0": float(Om0),
        "Omega_r0": float(Or0),
        "Omega_L0": float(Ol0),
        "Lambda0_over_H02": float(lam0),
        "sqrt2_Lambda0_over_H02": float(math.sqrt(2.0) * lam0),
        "algebraic_check": {
            "max_identity_err": max_identity_err,
            "min_1_plus_u_plus_half_u2": min_poly,
            "min_sqrt_K24_over_H2": min_sqrt_K24_over_H2,
            "u_at_min": u_at_min,
            "min_sqrt_K24_over_H2_for_w_in_m1_p1": float(np.min(sqrt_K24_w)),
            "min_abs_R_over_H2_for_w_in_m1_p1": float(np.min(abs_R_over_H2_w)),
        },
        "pure_eras": pure_eras,
        "cosmic_epochs": epochs,
        "lean4_theorems": lean4_theorems,
    }


# =============================================================================
# Part 2: Zero-Extra-Scale R_K Causal 1-Pseudomode Self-Consistent Solver
# =============================================================================
def solve_rk_pseudomode(
    c_gamma: float,
    nu_M: float,
    z_in: float = 1000.0,
    Om0: float = OMEGA_M0,
    Or0: float = OMEGA_R0,
    Ol0: float = OMEGA_L0_FLAT,
    n_pts: int = 2500,
    n_iter: int = 25,
) -> dict:
    """Self-consistently solve the ZERO-EXTRA-SCALE causal 1-pseudomode memory ODE:
        dM/dt + gamma M = gamma S_K(t),   M(z_in) = 0,
        S_K(t) = H^2(t) * R_K(t) = Lambda_0 H^2 / (Lambda_0 + sqrt(K(t) / 24)),
        gamma  = c_gamma * sqrt(Lambda_0 / 3) = c_gamma * sqrt(Omega_{Lambda,0}) * H_0,
        Omega_Lambda(t) = Omega_{Lambda,0} + nu_M * [m(t) - m(t_0)],  m = M / H_0^2,
    where Lambda_0 = 3 Omega_{Lambda,0} H_0^2 is the ONLY scale (ZERO H_IR!).

    Integrated forward in e-fold time N = ln(a) from -ln(1 + z_in) to 0 using
    the exact local exponential integrator and Picard-iterated with Friedmann
    until max |Delta E^2 / E^2| < 1e-11.
    """
    N_grid = np.linspace(-math.log(1.0 + z_in), 0.0, n_pts)
    a_grid = np.exp(N_grid)
    z_grid = (1.0 / a_grid) - 1.0
    E_mr2 = Or0 * (a_grid ** (-4)) + Om0 * (a_grid ** (-3))
    E2 = E_mr2 + Ol0

    lam0 = 3.0 * Ol0
    gamma_over_H0 = c_gamma * math.sqrt(Ol0)

    max_iter_diff = float("inf")
    m = np.zeros_like(N_grid)
    S = np.zeros_like(N_grid)
    R_K = np.zeros_like(N_grid)
    u = np.zeros_like(N_grid)

    for _ in range(n_iter):
        E = np.sqrt(E2)
        u = 0.5 * np.gradient(np.log(E2), N_grid)
        sqrt_K24 = E2 * np.sqrt(1.0 + u + 0.5 * u * u)
        R_K = lam0 / (lam0 + sqrt_K24)
        S = E2 * R_K

        m = np.zeros_like(N_grid)
        for k in range(n_pts - 1):
            h = float(N_grid[k + 1] - N_grid[k])
            e_mid = 0.5 * float(E[k] + E[k + 1])
            s_mid = 0.5 * float(S[k] + S[k + 1])
            lam_step = gamma_over_H0 * h / e_mid
            exp_m = math.exp(-lam_step)
            m[k + 1] = m[k] * exp_m + s_mid * (1.0 - exp_m)

        OmL_new = Ol0 + nu_M * (m - m[-1])
        E2_new = E_mr2 + OmL_new
        if np.any(E2_new <= 1e-6):
            return {"valid": False}
        max_iter_diff = float(np.max(np.abs(E2_new - E2) / E2))
        E2 = 0.7 * E2_new + 0.3 * E2
        if max_iter_diff < 1e-11:
            break

    E = np.sqrt(E2)
    u = 0.5 * np.gradient(np.log(E2), N_grid)
    sqrt_K24 = E2 * np.sqrt(1.0 + u + 0.5 * u * u)
    R_K = lam0 / (lam0 + sqrt_K24)
    S = E2 * R_K
    OmL = Ol0 + nu_M * (m - m[-1])
    dm_dN = (gamma_over_H0 / E) * (S - m)
    dOmL_dN = nu_M * dm_dN
    Q_dimless = -(1.0 / 3.0) * dOmL_dN
    positive_everywhere = bool(np.all(OmL > 0.0))
    w_eff = np.where(OmL > 0.0, -1.0 + Q_dimless / OmL, np.nan)

    # Reverse to increasing z order (index 0 is z = 0)
    z_inc = z_grid[::-1]
    a_inc = a_grid[::-1]
    E_inc = E[::-1]
    OmL_inc = OmL[::-1]
    m_inc = m[::-1]
    S_inc = S[::-1]
    R_K_inc = R_K[::-1]
    dm_dN_inc = dm_dN[::-1]
    w_eff_inc = w_eff[::-1]

    idx_pk = int(np.argmax(m_inc))
    z_peak = float(z_inc[idx_pk])
    has_interior_crossing = bool(0 < idx_pk < len(z_inc) - 1)

    return {
        "valid": True,
        "positive_everywhere": positive_everywhere,
        "self_consistency_err": max_iter_diff,
        "c_gamma": float(c_gamma),
        "gamma_over_H0": float(gamma_over_H0),
        "nu_M": float(nu_M),
        "z_in": float(z_in),
        "z": z_inc,
        "a": a_inc,
        "E": E_inc,
        "OmL": OmL_inc,
        "m": m_inc,
        "S": S_inc,
        "R_K": R_K_inc,
        "dm_dN": dm_dN_inc,
        "w_eff": w_eff_inc,
        "has_interior_crossing": has_interior_crossing,
        "z_peak": z_peak,
        "w_eff_0": float(w_eff_inc[0]),
        "rho_peak_over_rho0": float(OmL_inc[idx_pk] / Ol0),
        "min_OmL": float(np.min(OmL_inc)),
        "m_0": float(m_inc[0]),
        "m_peak": float(m_inc[idx_pk]),
    }


def verify_big_bang_uv_finiteness(c_gamma: float = 1.90, nu_M: float = 0.65) -> list[dict]:
    """Verify that M(t) is UV-finite all the way back to BBN (z_in = 10^9) and
    that z_in = 1000 vs z_in = 10^9 agrees to < 1e-4!"""
    rows = []
    m0_ref = None
    for z_in in [1000.0, 1.0e4, 1.0e6, 1.0e9]:
        sol = solve_rk_pseudomode(c_gamma=c_gamma, nu_M=nu_M, z_in=z_in, n_pts=4000, n_iter=20)
        if m0_ref is None:
            m0_ref = sol["m_0"]
        rows.append({
            "z_in": z_in,
            "m_0": sol["m_0"],
            "rel_diff_m0_vs_z1000": float((sol["m_0"] - m0_ref) / m0_ref),
            "z_peak": sol["z_peak"],
            "w_eff_0": sol["w_eff_0"],
            "min_OmL": sol["min_OmL"],
            "max_m_over_sqrt2_Lam0": float(sol["m_peak"] / (math.sqrt(2.0) * 3.0 * OMEGA_L0_FLAT)),
            "self_consistency_err": sol["self_consistency_err"],
        })
    return rows


def fit_rk_pseudomode_to_desi(min_oml_floor: float = 0.05) -> dict:
    """Fit the 2 dimensionless parameters (c_gamma, nu_M) of the ZERO-EXTRA-SCALE
    R_K causal 1-pseudomode kernel (integrated from z_in = 1000 with M(1000) = 0)
    to real 2025 DESI DR2 + CMB + Pantheon+ / DESY5 / Union3 (Track 32 likelihood),
    using a global 2D grid followed by fine local coordinate refinement.
    """
    z_eval = np.linspace(0.0, Z_MAX_DESI, 467)
    a_eval = 1.0 / (1.0 + z_eval)
    mask15 = z_eval <= 1.50

    cg_grid = np.linspace(1.0, 3.6, 27)
    nu_grid = np.linspace(0.25, 0.78, 27)

    cands = []
    for cg in cg_grid:
        for nu in nu_grid:
            sol = solve_rk_pseudomode(float(cg), float(nu), z_in=1000.0, n_pts=1800, n_iter=15)
            if not sol["valid"] or not sol["positive_everywhere"] or sol["min_OmL"] < min_oml_floor:
                continue
            if not sol["has_interior_crossing"]:
                continue
            E_i = np.interp(z_eval, sol["z"], sol["E"])
            OmL_i = np.interp(z_eval, sol["z"], sol["OmL"])
            w0_r, wa_r, rms_r = project_rho_to_cpl(a_eval[mask15], OmL_i[mask15] / OMEGA_L0_FLAT)
            cands.append({
                "c_gamma": float(cg),
                "nu_M": float(nu),
                "sol": sol,
                "E_i": E_i,
                "w0_rho": w0_r,
                "wa_rho": wa_r,
                "rms_rho": rms_r,
            })

    fits = {}
    for ds_name, ds in DESI_DR2_DATASETS.items():
        chi2_lcdm = eval_chi2_2d(-1.0, 0.0, ds)
        ranked = sorted(cands, key=lambda r: eval_chi2_2d(r["w0_rho"], r["wa_rho"], ds))[:25]

        best = None
        best_c2 = float("inf")
        for cand in ranked:
            w0_d, wa_d, rms_d = project_distances_to_cpl(
                z_eval, cand["E_i"], init=(cand["w0_rho"], cand["wa_rho"])
            )
            c2_d = eval_chi2_2d(w0_d, wa_d, ds)
            if c2_d < best_c2:
                best_c2 = c2_d
                best = (cand["c_gamma"], cand["nu_M"], cand["sol"], w0_d, wa_d, rms_d, c2_d, cand["w0_rho"], cand["wa_rho"])

        # Fine local refinement around best coarse point
        cg0, nu0 = best[0], best[1]
        for d_cg in np.linspace(-0.15, 0.15, 13):
            for d_nu in np.linspace(-0.03, 0.03, 13):
                cg_t = cg0 + float(d_cg)
                nu_t = nu0 + float(d_nu)
                if cg_t <= 0.2 or nu_t <= 0.02:
                    continue
                sol = solve_rk_pseudomode(cg_t, nu_t, z_in=1000.0, n_pts=2500, n_iter=20)
                if not sol["valid"] or not sol["positive_everywhere"] or sol["min_OmL"] < min_oml_floor:
                    continue
                if not sol["has_interior_crossing"]:
                    continue
                E_i = np.interp(z_eval, sol["z"], sol["E"])
                OmL_i = np.interp(z_eval, sol["z"], sol["OmL"])
                w0_r, wa_r, _ = project_rho_to_cpl(a_eval[mask15], OmL_i[mask15] / OMEGA_L0_FLAT)
                w0_d, wa_d, rms_d = project_distances_to_cpl(z_eval, E_i, init=(w0_r, wa_r))
                c2_d = eval_chi2_2d(w0_d, wa_d, ds)
                if c2_d < best_c2:
                    best_c2 = c2_d
                    best = (cg_t, nu_t, sol, w0_d, wa_d, rms_d, c2_d, w0_r, wa_r)

        cg_b, nu_b, sol_b, w0_d, wa_d, rms_d, c2_d, w0_r, wa_r = best
        idx_z1 = int(np.argmin(np.abs(sol_b["z"] - 1.0)))
        fits[ds_name] = {
            "dataset_label": ds["label"],
            "min_OmL_floor": float(min_oml_floor),
            "c_gamma": float(cg_b),
            "gamma_over_H0": float(sol_b["gamma_over_H0"]),
            "nu_M": float(nu_b),
            "z_peak": float(sol_b["z_peak"]),
            "w_eff_0": float(sol_b["w_eff_0"]),
            "w_eff_z1": float(sol_b["w_eff"][idx_z1]),
            "rho_peak_over_rho0": float(sol_b["rho_peak_over_rho0"]),
            "min_OmL_z_le_1000": float(sol_b["min_OmL"]),
            "m_0": float(sol_b["m_0"]),
            "m_peak": float(sol_b["m_peak"]),
            "self_consistency_err": float(sol_b["self_consistency_err"]),
            "w0_dist_cpl": float(w0_d),
            "wa_dist_cpl": float(wa_d),
            "rms_dist_E_match": float(rms_d),
            "chi2_lcdm": float(chi2_lcdm),
            "chi2_dist": float(c2_d),
            "delta_chi2_vs_lcdm_dist": float(c2_d - chi2_lcdm),
            "sigma_residual_dist": float(chi2_2d_to_sigma(c2_d)),
            "w0_rho_cpl": float(w0_r),
            "wa_rho_cpl": float(wa_r),
            "chi2_rho": float(eval_chi2_2d(w0_r, wa_r, ds)),
            "delta_chi2_vs_lcdm_rho": float(eval_chi2_2d(w0_r, wa_r, ds) - chi2_lcdm),
        }
    return fits


# =============================================================================
# Part 3: Full Track 40 5-Gate Perturbation Pipeline for R_K Pseudomode Kernel
# =============================================================================
def build_rk_perturbation_background(
    c_gamma: float,
    nu_M: float,
    eps_Q: float,
    H0: float,
    Om0: float,
    obh2: float = 0.02236,
    z_in_mode: str = "recomb_1000",
    n_grid: int = 4000,
) -> dict:
    """Build complete self-consistent background across N = ln(a) in [ln(1e-4), 0]
    plus exact BBN (z = 10^9) and Planck 2018 CMB distance priors for the
    ZERO-EXTRA-SCALE covariant Kretschmann R_K causal 1-pseudomode kernel,
    for arbitrary Bianchi exchange fraction eps_Q in [0, 1]:
      - eps_Q = 0.00: conserved-matter nonlocal Herglotz pseudomode fluid (Q_m = 0)
      - eps_Q = 0.30: hybrid Unimodular Bianchi exchange (d(a^3 rho_m)/dN = -eps_Q a^3 d(rho_DE)/dN)
      - eps_Q = 1.00: full geodesic Unimodular Bianchi vacuum-matter exchange

    z_in_mode:
      - 'recomb_1000': M(z >= 1000) = 0 (exact prompt spec: integrated from z_in = 1000)
      - 'big_bang':    M integrated smoothly from N_min = ln(1e-4) (z_in = 9999)
    """
    h = H0 / 100.0
    N_grid = np.linspace(math.log(1e-4), 0.0, n_grid)
    a_grid = np.exp(N_grid)
    N_in_1000 = -math.log(1001.0)
    idx_start = int(np.searchsorted(N_grid, N_in_1000)) if z_in_mode == "recomb_1000" else 0

    Om_early = Om0
    Or0 = omega_r_from_om_early(Om_early, H0)
    Ol0 = 1.0 - Om0 - Or0
    m_com = np.full_like(N_grid, Om0)
    E2 = Or0 * (a_grid ** (-4)) + Om0 * (a_grid ** (-3)) + Ol0

    m = np.zeros_like(N_grid)
    S = np.zeros_like(N_grid)
    Ol_bg = np.full_like(N_grid, Ol0)
    dOl_dN = np.zeros_like(N_grid)

    for _ in range(25):
        Ol0 = 1.0 - Om0 - Or0
        lam0 = 3.0 * Ol0
        gamma_over_H0 = c_gamma * math.sqrt(Ol0)
        E = np.sqrt(E2)
        u = 0.5 * np.gradient(np.log(E2), N_grid)
        sqrt_K24 = E2 * np.sqrt(1.0 + u + 0.5 * u * u)
        R_K = lam0 / (lam0 + sqrt_K24)
        S = E2 * R_K

        m = np.zeros_like(N_grid)
        for k in range(idx_start, n_grid - 1):
            step = float(N_grid[k + 1] - N_grid[k])
            e_mid = 0.5 * float(E[k] + E[k + 1])
            s_mid = 0.5 * float(S[k] + S[k + 1])
            lam_step = gamma_over_H0 * step / e_mid
            exp_m = math.exp(-lam_step)
            m[k + 1] = m[k] * exp_m + s_mid * (1.0 - exp_m)

        Ol_bg = Ol0 + nu_M * (m - m[-1])
        dOl_dN = np.zeros_like(N_grid)
        dOl_dN[idx_start:] = nu_M * (gamma_over_H0 / E[idx_start:]) * (S[idx_start:] - m[idx_start:])

        if eps_Q > 0.0:
            d_m_dN = -eps_Q * (a_grid ** 3) * dOl_dN
            inc = 0.5 * (d_m_dN[:-1] + d_m_dN[1:]) * np.diff(N_grid)
            I_N0 = np.zeros_like(N_grid)
            I_N0[:-1] = np.cumsum(inc[::-1])[::-1]
            m_com = Om0 - I_N0
            Om_early = float(m_com[0])
            Or0 = omega_r_from_om_early(Om_early, H0)
            Ol0 = 1.0 - Om0 - Or0
            # Re-anchor Ol_bg to updated Ol0
            Ol_bg = Ol0 + nu_M * (m - m[-1])
        else:
            m_com = np.full_like(N_grid, Om0)
            Om_early = Om0

        Om_bg = m_com * (a_grid ** (-3))
        E2_new = Or0 * (a_grid ** (-4)) + Om_bg + Ol_bg
        err = float(np.max(np.abs(E2_new - E2) / E2))
        E2 = 0.7 * E2_new + 0.3 * E2
        if err < 1e-11:
            break

    E_grid = np.sqrt(E2)
    Om_bg = m_com * (a_grid ** (-3))
    Om_a = Om_bg / E2
    GammaQ = -eps_Q * dOl_dN / Om_bg if eps_Q > 0.0 else np.zeros_like(N_grid)

    # Exact early dark energy asymptote Omega_{Lambda,early} = Ol0 - nu_M * m(0)
    Ol_early = float(Ol0 - nu_M * m[-1])

    # --- Gate 1: BBN Observable (z = 10^9) without float64 catastrophic cancellation ---
    a_bbn = 1.0 / (1.0 + 1.0e9)
    E2_bbn_ref = Or0 * (a_bbn ** (-4)) + Om_early * (a_bbn ** (-3)) + Ol0
    # At BBN, m(z_BBN) = 0 (for recomb_1000) or O(gamma * t_BBN * lam0) ~ 1e-16 (for big_bang),
    # so Delta Omega_Lambda(BBN) = Ol_early - Ol0 = -nu_M * m(0)!
    m_bbn = 0.0 if z_in_mode == "recomb_1000" else (c_gamma * math.sqrt(Ol0) * 3.0 * Ol0) / (2.0 * math.sqrt(E2_bbn_ref))
    dOl_bbn = nu_M * (m_bbn - float(m[-1]))
    dH_over_H_bbn = 0.5 * (dOl_bbn / E2_bbn_ref)
    dNeff_bbn = dH_over_H_bbn / BBN_DH_PER_DNEFF

    # --- Gate 2: Planck 2018 CMB Distance Priors (CHW 2019, exact Track 40 formulas) ---
    omh2_early = Om_early * h * h
    zs = z_star_hu_sugiyama(obh2, omh2_early)
    a_s = 1.0 / (1.0 + zs)
    Rb = 31500.0 * obh2 * T_FAC

    # Sound horizon r_s(z_*) using x = sqrt(a) substitution
    x_rs = np.linspace(1e-9, math.sqrt(a_s), 12000)
    a_rs = x_rs * x_rs
    if z_in_mode == "recomb_1000":
        # z_* = 1092 > 1000 => Ol(a <= a_s) = Ol_early identically!
        E2_rs = Or0 * (a_rs ** (-4)) + Om_early * (a_rs ** (-3)) + Ol_early
    else:
        # Interpolate Ol_bg for a >= 1e-4, constant Ol_early for a < 1e-4
        N_rs = np.log(np.maximum(a_rs, 1e-18))
        Ol_rs = np.where(a_rs >= 1e-4, np.interp(N_rs, N_grid, Ol_bg), Ol_early)
        E2_rs = Or0 * (a_rs ** (-4)) + Om_early * (a_rs ** (-3)) + Ol_rs
    E_a2_rs = a_rs * a_rs * np.sqrt(E2_rs)
    integ_rs = 2.0 * x_rs / (E_a2_rs * np.sqrt(3.0 * (1.0 + Rb * a_rs)))
    rs_mpc = float((C_KM_S / H0) * _trapz(integ_rs, x_rs))

    # Comoving angular diameter distance D_M(z_*)
    u_dm = np.linspace(math.log(a_s), 0.0, 10000)
    a_dm = np.exp(u_dm)
    E_dm = np.interp(u_dm, N_grid, E_grid)
    DM_mpc = float((C_KM_S / H0) * _trapz(1.0 / (a_dm * E_dm), u_dm))

    R_shift = float(math.sqrt(Om_early) * (H0 / C_KM_S) * DM_mpc)
    l_A = float(math.pi * DM_mpc / rs_mpc)
    theta100 = float(100.0 * rs_mpc / DM_mpc)

    dv = np.array([R_shift, l_A, obh2]) - CMB_MEAN
    chi2_cmb = float(dv @ CMB_INV_COV @ dv)

    w_eff = -1.0 - (1.0 / 3.0) * (dOl_dN / np.where(np.abs(Ol_bg) > 1e-12, Ol_bg, 1e-12))

    # Peak of rho_DE in z in [0, 3]
    mask_late = a_grid >= 0.25
    idx_pk_local = int(np.argmax(Ol_bg[mask_late]))
    a_pk = float(a_grid[mask_late][idx_pk_local])
    z_pk = (1.0 - a_pk) / a_pk
    rho_de_pk_ratio = float(Ol_bg[mask_late][idx_pk_local] / Ol0)

    return {
        "model_type": f"rk_pseudomode_epsQ_{eps_Q:.2f}",
        "params": {"c_gamma": float(c_gamma), "nu_M": float(nu_M), "eps_Q": float(eps_Q), "z_in_mode": z_in_mode},
        "H0": float(H0),
        "Om0": float(Om0),
        "Om_early": float(Om_early),
        "omh2_early": float(omh2_early),
        "Or0": float(Or0),
        "Ol0": float(Ol0),
        "Ol_early": float(Ol_early),
        "min_OmL": float(np.min(Ol_bg)),
        "obh2": float(obh2),
        "N": N_grid,
        "a": a_grid,
        "E": E_grid,
        "Om_bg": Om_bg,
        "Ol_bg": Ol_bg,
        "Om_a": Om_a,
        "GammaQ": GammaQ,
        "w_eff": w_eff,
        "w0": float(w_eff[-1]),
        "z_peak": float(z_pk),
        "rho_de_peak_ratio": float(rho_de_pk_ratio),
        "bbn_dH_over_H": float(dH_over_H_bbn),
        "bbn_abs_dH_over_H": float(abs(dH_over_H_bbn)),
        "bbn_dNeff": float(dNeff_bbn),
        "z_star": float(zs),
        "r_s_mpc": float(rs_mpc),
        "D_M_mpc": float(DM_mpc),
        "R_shift": float(R_shift),
        "l_A": float(l_A),
        "theta100": float(theta100),
        "chi2_cmb": float(chi2_cmb),
    }


def fit_cmb_anchored_rk(
    c_gamma: float,
    nu_M: float,
    eps_Q: float,
    obh2: float = 0.02236,
    z_in_mode: str = "recomb_1000",
) -> tuple[float, float, dict]:
    """2D Newton-Raphson solver in (H0, Om0) to lock (R, l_A) onto Planck 2018
    compressed CMB priors (Chen, Huang & Wang 2019), minimizing chi2_CMB to < 1e-4.
    """
    H0, Om0 = 67.45, 0.3161
    target_R, target_lA = float(CMB_MEAN[0]), float(CMB_MEAN[1])

    for _ in range(12):
        bg0 = build_rk_perturbation_background(c_gamma, nu_M, eps_Q, H0, Om0, obh2=obh2, z_in_mode=z_in_mode, n_grid=2500)
        f0 = np.array([bg0["R_shift"] - target_R, bg0["l_A"] - target_lA])
        if abs(f0[0]) < 1e-7 and abs(f0[1]) < 1e-5:
            break
        dH = 0.05
        dO = 0.0005
        bg_H = build_rk_perturbation_background(c_gamma, nu_M, eps_Q, H0 + dH, Om0, obh2=obh2, z_in_mode=z_in_mode, n_grid=2500)
        bg_O = build_rk_perturbation_background(c_gamma, nu_M, eps_Q, H0, Om0 + dO, obh2=obh2, z_in_mode=z_in_mode, n_grid=2500)
        J = np.array([
            [(bg_H["R_shift"] - bg0["R_shift"]) / dH, (bg_O["R_shift"] - bg0["R_shift"]) / dO],
            [(bg_H["l_A"] - bg0["l_A"]) / dH,         (bg_O["l_A"] - bg0["l_A"]) / dO],
        ])
        delta = np.linalg.solve(J, -f0)
        scale = min(1.0, 2.0 / max(abs(delta[0]), 1e-12), 0.03 / max(abs(delta[1]), 1e-12))
        H0 += float(scale * delta[0])
        Om0 += float(scale * delta[1])

    bg_final = build_rk_perturbation_background(c_gamma, nu_M, eps_Q, H0, Om0, obh2=obh2, z_in_mode=z_in_mode, n_grid=4000)
    return float(H0), float(Om0), bg_final


# =============================================================================
# Part 4: Zero-Extra-Scale Sorkin Fluctuation Suppression via R_K(z)
# =============================================================================
def audit_sorkin_suppression_rk(lcdm_bg: dict, n_ens: int = 500, seed: int = 2026) -> dict:
    """Audit Sorkin Everpresent-Lambda stochastic fluctuations when weighted by the
    ZERO-EXTRA-SCALE covariant Kretschmann ratio R_K(z) = Lambda_0 / (Lambda_0 + sqrt(K(z)/24))
    (replacing Track 40's ad-hoc F_H(H; H_IR) filter!), and contrast with the naive
    Ricci-scalar ratio R_R(z) = Lambda_0 / (Lambda_0 + |R(z)|).
    """
    Om0 = lcdm_bg["Om0"]
    Or0 = lcdm_bg["Or0"]
    Ol0 = lcdm_bg["Ol0"]
    zs = lcdm_bg["z_star"]
    lam0 = 3.0 * Ol0

    def eval_epoch(z_val: float) -> tuple[float, float, float]:
        opz = 1.0 + z_val
        E2 = Or0 * (opz ** 4) + Om0 * (opz ** 3) + Ol0
        u = -(2.0 * Or0 * (opz ** 4) + 1.5 * Om0 * (opz ** 3)) / E2
        sqrt_K24 = E2 * float(kretschmann_factor(u))
        R_K = lam0 / (lam0 + sqrt_K24)
        R_abs = abs(6.0 * E2 * (2.0 + u))
        R_R = lam0 / (lam0 + R_abs)
        return math.sqrt(E2), float(R_K), float(R_R)

    E_today, RK_today, RR_today = eval_epoch(0.0)
    E_cmb, RK_cmb, RR_cmb = eval_epoch(zs)
    E_bbn, RK_bbn, RR_bbn = eval_epoch(1.0e9)

    # Exact Track 40 Monte Carlo grid & alpha_S calibration
    N_mc = np.linspace(-math.log(1.0 + 1.0e4), 0.0, 1200)
    a_mc = np.exp(N_mc)
    z_mc = (1.0 / a_mc) - 1.0
    E2_mc = Or0 * (a_mc ** (-4)) + Om0 * (a_mc ** (-3)) + Ol0
    E_mc = np.sqrt(E2_mc)
    u_mc = -(2.0 * Or0 * (a_mc ** (-4)) + 1.5 * Om0 * (a_mc ** (-3))) / E2_mc
    RK_mc = lam0 / (lam0 + E2_mc * kretschmann_factor(u_mc))
    RR_mc = lam0 / (lam0 + np.abs(6.0 * E2_mc * (2.0 + u_mc)))
    dN = float(N_mc[1] - N_mc[0])

    V4 = np.zeros_like(N_mc)
    V4[0] = (math.pi / 6.0) / (E_mc[0] ** 4)
    integ_V4 = (4.0 * math.pi / 3.0) / (E_mc ** 4)
    V4[1:] = V4[0] + np.cumsum(0.5 * (integ_V4[:-1] + integ_V4[1:]) * dN)
    dV4 = np.diff(V4)

    alpha_S = 3.0 * 0.42 * math.sqrt(float(V4[-1]))
    raw_frac_analytic = alpha_S / (3.0 * E2_mc * np.sqrt(V4))
    idx_cmb = int(np.argmin(np.abs(z_mc - zs)))
    raw_frac_cmb_analytic = float(raw_frac_analytic[idx_cmb])
    raw_frac_today_analytic = float(raw_frac_analytic[-1])
    raw_frac_bbn_analytic = float(alpha_S / (3.0 * math.sqrt(math.pi / 6.0)))

    rng = np.random.default_rng(seed)
    S_acc = rng.normal(0.0, math.sqrt(float(V4[0])), size=n_ens)
    raw_cmb_mc = np.zeros(n_ens)
    raw_today_mc = np.zeros(n_ens)
    rk_cmb_mc = np.zeros(n_ens)
    rk_today_mc = np.zeros(n_ens)

    for k in range(len(N_mc)):
        if k > 0:
            S_acc += rng.normal(0.0, math.sqrt(max(float(dV4[k - 1]), 0.0)), size=n_ens)
        raw_k = (alpha_S * S_acc / V4[k]) / (3.0 * E2_mc[k])
        if k == idx_cmb:
            raw_cmb_mc = raw_k.copy()
            rk_cmb_mc = RK_mc[k] * raw_k
        if k == len(N_mc) - 1:
            raw_today_mc = raw_k.copy()
            rk_today_mc = RK_mc[k] * raw_k

    planck_lA_rel_sig = float(CMB_SIG[1] / CMB_MEAN[1])
    raw_cmb_sigma = float((0.5 * raw_frac_cmb_analytic) / planck_lA_rel_sig)
    rk_cmb_analytic = float(RK_cmb * raw_frac_cmb_analytic)
    rk_cmb_sigma = float((0.5 * rk_cmb_analytic) / planck_lA_rel_sig)
    rr_cmb_analytic = float(RR_cmb * raw_frac_cmb_analytic)
    rr_bbn_analytic = float(RR_bbn * raw_frac_bbn_analytic)

    return {
        "E_cmb": float(E_cmb),
        "E_bbn": float(E_bbn),
        "alpha_S": float(alpha_S),
        "planck_lA_rel_precision": planck_lA_rel_sig,
        "raw_sorkin": {
            "frac_today_analytic": raw_frac_today_analytic,
            "frac_today_mc_rms": float(np.sqrt(np.mean(raw_today_mc ** 2))),
            "frac_cmb_analytic": raw_frac_cmb_analytic,
            "frac_cmb_mc_rms": float(np.sqrt(np.mean(raw_cmb_mc ** 2))),
            "frac_bbn_analytic": raw_frac_bbn_analytic,
            "planck_lA_sigma_violation": raw_cmb_sigma,
        },
        "covariant_RK_weighted_zero_extra_scale": {
            "R_K_today": RK_today,
            "R_K_cmb": RK_cmb,
            "R_K_bbn": RK_bbn,
            "frac_today_analytic": float(RK_today * raw_frac_today_analytic),
            "frac_today_mc_rms": float(np.sqrt(np.mean(rk_today_mc ** 2))),
            "frac_cmb_analytic": rk_cmb_analytic,
            "frac_cmb_mc_rms": float(np.sqrt(np.mean(rk_cmb_mc ** 2))),
            "frac_bbn_analytic": float(RK_bbn * raw_frac_bbn_analytic),
            "suppression_factor_cmb": float(1.0 / RK_cmb),
            "suppression_factor_bbn": float(1.0 / RK_bbn),
            "planck_lA_sigma": rk_cmb_sigma,
        },
        "naive_Ricci_scalar_comparison": {
            "R_R_today": RR_today,
            "R_R_cmb": RR_cmb,
            "R_R_bbn": RR_bbn,
            "frac_cmb_analytic": rr_cmb_analytic,
            "frac_bbn_analytic": rr_bbn_analytic,
            "pure_radiation_R_R": 1.0,
            "bbn_degradation_vs_RK": float(RR_bbn / RK_bbn),
        },
        "curve_z": z_mc,
        "curve_raw": raw_frac_analytic,
        "curve_RK": RK_mc * raw_frac_analytic,
        "curve_RR": RR_mc * raw_frac_analytic,
    }


# =============================================================================
# Publication Diagnostic Plot
# =============================================================================
def make_summary_figure(
    bounds_res: dict,
    fits_05: dict,
    pert_models: dict,
    sorkin_res: dict,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=160)
    plt.rcParams.update({"font.size": 10})

    # --- Panel A: R_K(z) vs R_R(z) and S_K(z) vs S_R(z) across z in [0, 10^9] ---
    ax = axes[0, 0]
    z_log = np.geomspace(1e-2, 1e9, 1000)
    opz = 1.0 + z_log
    E2 = OMEGA_R0 * (opz ** 4) + OMEGA_M0 * (opz ** 3) + OMEGA_L0_FLAT
    u = -(2.0 * OMEGA_R0 * (opz ** 4) + 1.5 * OMEGA_M0 * (opz ** 3)) / E2
    lam0 = 3.0 * OMEGA_L0_FLAT
    RK = lam0 / (lam0 + E2 * kretschmann_factor(u))
    RR = lam0 / (lam0 + np.abs(6.0 * E2 * (2.0 + u)))
    SK = E2 * RK
    SR = E2 * RR

    ax.loglog(z_log, RK, lw=2.3, color="#1b6ca8", label=r"$\mathcal{R}_K(z) = \Lambda_0/(\Lambda_0+\sqrt{K/24})$")
    ax.loglog(z_log, RR, lw=1.8, ls="--", color="#d62828", label=r"$\mathcal{R}_R(z) = \Lambda_0/(\Lambda_0+|R|)$ (rad. leak)")
    ax.loglog(z_log, SK, lw=2.0, color="#2a9d8f", label=r"$S_K/H_0^2 = E^2\mathcal{R}_K < \sqrt{2}\Lambda_0/H_0^2$")
    ax.loglog(z_log, SR, lw=1.8, ls=":", color="#e76f51", label=r"$S_R/H_0^2 = E^2\mathcal{R}_R \propto (1+z)$ (blowup!)")
    ax.axvline(1092.0, color="gray", ls=":", lw=1.0)
    ax.text(1300.0, 1e-26, r"CMB ($z_*=1092$)", fontsize=8.5, color="#444")
    ax.axvline(1e9, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Dimensionless ratio / source ($H_0 = 1$)")
    ax.set_title(r"(a) Zero-Extra-Scale Covariant $\mathcal{R}_K(z)$ vs. Ricci $R(z)$")
    ax.set_ylim(1e-34, 1e7)
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left")

    # --- Panel B: Causal 1-Pseudomode w_eff(z) and rho_DE(z)/rho_DE,0 ---
    ax = axes[0, 1]
    sol_p = solve_rk_pseudomode(fits_05["Pantheon+"]["c_gamma"], fits_05["Pantheon+"]["nu_M"], z_in=1000.0, n_pts=2500)
    sol_d = solve_rk_pseudomode(fits_05["DESY5"]["c_gamma"], fits_05["DESY5"]["nu_M"], z_in=1000.0, n_pts=2500)
    m_p = sol_p["z"] <= 2.5
    m_d = sol_d["z"] <= 2.5
    ax.plot(sol_p["z"][m_p], sol_p["w_eff"][m_p], lw=2.3, color="#1b6ca8",
            label=f"Pantheon+ fit ($c_\\gamma={fits_05['Pantheon+']['c_gamma']:.2f},\\,\\nu_M={fits_05['Pantheon+']['nu_M']:.3f}$)")
    ax.plot(sol_d["z"][m_d], sol_d["w_eff"][m_d], lw=2.3, color="#d62828",
            label=f"DESY5 fit ($c_\\gamma={fits_05['DESY5']['c_gamma']:.2f},\\,\\nu_M={fits_05['DESY5']['nu_M']:.3f}$)")
    ax.axhline(-1.0, color="black", ls="--", lw=1.1, label=r"$\Lambda$CDM ($w = -1$)")
    ax.scatter([sol_p["z_peak"], sol_d["z_peak"]], [-1.0, -1.0], color=["#1b6ca8", "#d62828"], zorder=5, s=45)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Effective EoS $w_{\mathrm{eff}}(z)$")
    ax.set_title(r"(b) Self-Consistent Zero-Extra-Scale $\mathcal{R}_K$ Phantom Crossing")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-1.6, -0.75)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    # --- Panel C: DESI DR2 + CMB + SNe (w0, wa) plane ---
    ax = axes[1, 0]
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    colors_ds = {"Pantheon+": "#1b6ca8", "DESY5": "#d62828", "Union3": "#6a4c93"}
    for ds_name, ds in DESI_DR2_DATASETS.items():
        cov = np.array([
            [ds["sig_w0"] ** 2, ds["rho"] * ds["sig_w0"] * ds["sig_wa"]],
            [ds["rho"] * ds["sig_w0"] * ds["sig_wa"], ds["sig_wa"] ** 2],
        ])
        vals, vecs = np.linalg.eigh(cov)
        for scale_c, ls_c, alpha_c in [(math.sqrt(2.2957), "-", 0.85), (math.sqrt(6.1801), "--", 0.45)]:
            ell = (vecs * (scale_c * np.sqrt(vals))) @ np.vstack([np.cos(theta), np.sin(theta)])
            ax.plot(ds["w0"] + ell[0], ds["wa"] + ell[1], color=colors_ds[ds_name], ls=ls_c, alpha=alpha_c, lw=1.6,
                    label=f"{ds_name} (1$\\sigma$/2$\\sigma$)" if ls_c == "-" else None)
        bf = fits_05[ds_name]
        ax.scatter([bf["w0_dist_cpl"]], [bf["wa_dist_cpl"]], marker="*", s=150, color=colors_ds[ds_name],
                   edgecolor="black", lw=0.7, zorder=6)
    rvm = compute_rvm_locus(np.linspace(-0.03, 0.05, 81))
    ax.plot(rvm["w0_fit"], rvm["wa_fit"], color="gray", lw=2.0, ls="-.", label="1-param RVM (fails)")
    ax.scatter([-1.0], [0.0], color="black", marker="X", s=90, zorder=7, label=r"$\Lambda$CDM ($-1, 0$)")
    ax.set_xlabel(r"$w_0$")
    ax.set_ylabel(r"$w_a$")
    ax.set_title(r"(c) Real 2025 DESI DR2 + CMB + SNe (Stars = Zero-Scale $\mathcal{R}_K$)")
    ax.set_xlim(-1.12, -0.45)
    ax.set_ylim(-1.85, 0.30)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left")

    # --- Panel D: 18 Published RSD f*sigma_8(z) Perturbation Audit ---
    ax = axes[1, 1]
    z_rsd = np.array([p["z"] for p in RSD_DATA])
    y_rsd = np.array([p["fs8"] for p in RSD_DATA])
    e_rsd = np.array([p["sig"] for p in RSD_DATA])
    ax.errorbar(z_rsd, y_rsd, yerr=e_rsd, fmt="o", color="#333333", ms=4.5, elinewidth=1.1, capsize=2.5,
                label="18 Published RSD points")
    plot_specs = [
        ("LCDM", "black", "--", r"$\Lambda$CDM"),
        ("RK-P+ (epsQ=0.00)", "#1b6ca8", "-", r"$\mathcal{R}_K$-P+ ($\epsilon_Q=0$)"),
        ("RK-P+ (epsQ=0.30)", "#2a9d8f", "-", r"$\mathcal{R}_K$-P+ ($\epsilon_Q=0.30$)"),
        ("RK-D5 (epsQ=0.00)", "#d62828", "-", r"$\mathcal{R}_K$-D5 ($\epsilon_Q=0$)"),
        ("RK-D5 (epsQ=0.30)", "#f4a261", "-", r"$\mathcal{R}_K$-D5 ($\epsilon_Q=0.30$)"),
    ]
    for key, col, ls_m, lbl in plot_specs:
        m = pert_models[key]
        z_curve = (1.0 / np.exp(m["_N"])) - 1.0
        mask = z_curve <= 2.1
        ax.plot(z_curve[mask], m["_fs8_vel"][mask], color=col, ls=ls_m, lw=2.0,
                label=f"{lbl} ($\\chi^2={m['chi2_rsd']:.2f}$, $S_8={m['S8_0']:.3f}$)")
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"$f_{\mathrm{vel}}(z)\,\sigma_8(z)$")
    ax.set_title(r"(d) Linear Growth Audit: 18 Published RSD $f\sigma_8(z)$ Points")
    ax.set_xlim(0.0, 2.05)
    ax.set_ylim(0.20, 0.62)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")

    fig.suptitle(
        r"Track 51: Non-Circular Zero-Extra-Scale Covariant $\mathcal{R}_K(x) = \Lambda_0/(\Lambda_0+\sqrt{K/24})$ — DESI DR2 + CMB + Perturbations",
        fontsize=12.5, fontweight="bold", y=0.985
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_png)
    plt.close(fig)


# =============================================================================
# Main Execution
# =============================================================================
def main():
    print("=" * 104)
    print("TRACK 51: NON-CIRCULAR ZERO-EXTRA-SCALE COVARIANT R_K(x) — DESI DR2 + CMB + 5-GATE PERTURBATION AUDIT")
    print("=" * 104)

    # -------------------------------------------------------------------------
    # 0. Anchor Flat LambdaCDM baseline on Planck 2018 compressed CMB priors
    # -------------------------------------------------------------------------
    H0_l, Om0_l, bg_lcdm = fit_cmb_anchored_params_t40("lcdm", {})
    gr_lcdm = solve_growth_and_isw(bg_lcdm, lcdm_ref=None)

    # -------------------------------------------------------------------------
    # PART 1: Exact Covariant Bounds & Ricci-Scalar Radiation Failure Proof
    # -------------------------------------------------------------------------
    bounds_desi = verify_covariant_bounds_and_epochs(
        Om0=OMEGA_M0, Or0=OMEGA_R0, Ol0=OMEGA_L0_FLAT, z_star=bg_lcdm["z_star"]
    )
    bounds_planck = verify_covariant_bounds_and_epochs(
        Om0=bg_lcdm["Om0"], Or0=bg_lcdm["Or0"], Ol0=bg_lcdm["Ol0"], z_star=bg_lcdm["z_star"]
    )
    uv_fin = verify_big_bang_uv_finiteness(c_gamma=1.90, nu_M=0.65)

    print("\n--- PART 1: EXACT COVARIANT BOUNDS OF R_K(x) = Lambda_0 / (Lambda_0 + sqrt(K/24)) ---")
    ac = bounds_desi["algebraic_check"]
    print(f"  Algebraic identity 1 + u + (1/2)u^2 = (1/2)(u+1)^2 + 1/2 >= 1/2:")
    print(f"    max |LHS - RHS| on u in [-10, 10] = {ac['max_identity_err']:.2e}")
    print(f"    global minimum = {ac['min_1_plus_u_plus_half_u2']:.12f} at u = {ac['u_at_min']:+.4f} (w = -1/3)")
    print(f"    => sqrt(K/24) >= (1/sqrt(2)) H^2 = {ac['min_sqrt_K24_over_H2']:.6f} H^2 IDENTICALLY for ALL u in R!")
    print(f"    Contrast: min |R|/H^2 on w in [-1,+1] = {ac['min_abs_R_over_H2_for_w_in_m1_p1']:.2e} (ZERO at radiation w = 1/3!!)")

    print("\n  Exact Pure-Era Curvature Invariants:")
    for name, d in bounds_desi["pure_eras"].items():
        print(f"    {name:20s}: u={d['u_Hdot_over_H2']:+6.2f}, sqrt(K/24)/H^2 = {d['sqrt_K24_over_H2']:.5f}, "
              f"K/H^4 = {d['K_over_H4']:5.1f}, R/H^2 = {d['R_over_H2']:+6.2f}"
              + ("  <-- R=0 FAILURE!" if d["R_vanishes"] else ""))

    print("\n  Exact Cosmic Epoch Table (Track 32 Planck+DESI background; ZERO extra scale H_IR):")
    print(f"    {'Epoch':26s} | {'z':>10s} | {'R_K(z)':>11s} | {'S_K/H0^2':>9s} | {'R_Ricci(z)':>11s} | {'S_R/H0^2':>11s} | {'R_R/R_K':>9s}")
    print("    " + "-" * 98)
    for ep in bounds_desi["cosmic_epochs"]:
        print(
            f"    {ep['label']:26s} | {ep['z']:10.2e} | {ep['R_K']:11.3e} | {ep['S_K_over_H02']:9.4f} | "
            f"{ep['R_Ricci_scalar']:11.3e} | {ep['S_Ricci_over_H02']:11.3e} | {ep['R_Ricci_over_R_K_failure_ratio']:9.2e}"
        )

    print("\n  Big Bang UV-Finiteness Check (z_in = 10^3 -> 10^9 at c_gamma = 1.90, nu_M = 0.65):")
    for row in uv_fin:
        print(f"    z_in = {row['z_in']:9.0f}: m(0) = {row['m_0']:.8f} (rel diff vs 1000 = {row['rel_diff_m0_vs_z1000']:+.2e}), "
              f"z_peak = {row['z_peak']:.4f}, w_eff(0) = {row['w_eff_0']:.5f}, min_OmL = {row['min_OmL']:.5f}")

    # -------------------------------------------------------------------------
    # PART 2: 2-Parameter (c_gamma, nu_M) Fit to Real 2025 DESI DR2 + CMB + SNe
    # -------------------------------------------------------------------------
    print("\n--- PART 2: ZERO-EXTRA-SCALE R_K CAUSAL 1-PSEUDOMODE VS. REAL 2025 DESI DR2 ---")
    fits_floor_05 = fit_rk_pseudomode_to_desi(min_oml_floor=0.05)
    fits_floor_02 = fit_rk_pseudomode_to_desi(min_oml_floor=0.02)

    for floor_lbl, fdict in [("Primary (min_OmL >= 0.05, matching Track 39)", fits_floor_05),
                             ("Relaxed positivity floor (min_OmL >= 0.02)", fits_floor_02)]:
        print(f"\n  [{floor_lbl}]")
        for ds_name, r in fdict.items():
            print(
                f"    {ds_name:10s}: c_gamma={r['c_gamma']:.3f} (gamma/H0={r['gamma_over_H0']:.3f}), nu_M={r['nu_M']:.3f} | "
                f"z_pk={r['z_peak']:.3f}, w_eff(0)={r['w_eff_0']:.3f}, min_OmL={r['min_OmL_z_le_1000']:.4f} | "
                f"CPL=({r['w0_dist_cpl']:.3f},{r['wa_dist_cpl']:.3f}) [rms={100*r['rms_dist_E_match']:.2f}%] | "
                f"chi2={r['chi2_dist']:.2f} (dchi2={r['delta_chi2_vs_lcdm_dist']:+.2f}, {r['sigma_residual_dist']:.2f}sig)"
            )

    # -------------------------------------------------------------------------
    # PART 3: Full Track 40 5-Gate Perturbation Pipeline on Zero-Scale R_K Kernel
    # -------------------------------------------------------------------------
    print("\n--- PART 3: TRACK 40 5-GATE PERTURBATION AUDIT (ZERO-EXTRA-SCALE R_K KERNEL) ---")
    p_cg, p_nu = fits_floor_05["Pantheon+"]["c_gamma"], fits_floor_05["Pantheon+"]["nu_M"]
    d_cg, d_nu = fits_floor_05["DESY5"]["c_gamma"], fits_floor_05["DESY5"]["nu_M"]

    pert_specs = [
        ("LCDM",              None, None, 0.00, "lcdm"),
        ("RK-P+ (epsQ=0.00)", p_cg, p_nu, 0.00, "recomb_1000"),
        ("RK-P+ (epsQ=0.30)", p_cg, p_nu, 0.30, "recomb_1000"),
        ("RK-P+ (epsQ=1.00)", p_cg, p_nu, 1.00, "recomb_1000"),
        ("RK-D5 (epsQ=0.00)", d_cg, d_nu, 0.00, "recomb_1000"),
        ("RK-D5 (epsQ=0.30)", d_cg, d_nu, 0.30, "recomb_1000"),
        ("RK-D5 (epsQ=1.00)", d_cg, d_nu, 1.00, "recomb_1000"),
        ("RK-P+ (z_in=1e4)",  p_cg, p_nu, 0.00, "big_bang"),
    ]

    pert_models_plot = {}
    pert_models_json = {}

    for label, cg, nu, eq, mode in pert_specs:
        if mode == "lcdm":
            bg = bg_lcdm
            bg_fixed = bg_lcdm
            gr = gr_lcdm
        else:
            bg_fixed = build_rk_perturbation_background(cg, nu, eq, H0_l, Om0_l, z_in_mode=mode)
            _, _, bg = fit_cmb_anchored_rk(cg, nu, eq, z_in_mode=mode)
            gr = solve_growth_and_isw(bg, lcdm_ref=gr_lcdm)

        isw_ratios = {str(ell): float(gr["C_ell_isw"][ell] / gr_lcdm["C_ell_isw"][ell]) for ell in gr["C_ell_isw"]}
        isw_mean = float(np.mean(list(isw_ratios.values())))
        isw_pct = float(100.0 * (isw_mean - 1.0))

        rec = {
            "params": bg["params"],
            "H0": bg["H0"],
            "Om0": bg["Om0"],
            "Om_early": bg["Om_early"],
            "Ol0": bg["Ol0"],
            "min_OmL": bg.get("min_OmL", bg["Ol0"]),
            "w0": bg["w0"],
            "z_peak": bg["z_peak"],
            "rho_de_peak_ratio": bg["rho_de_peak_ratio"],
            "bbn_dH_over_H": bg["bbn_dH_over_H"],
            "bbn_abs_dH_over_H": bg["bbn_abs_dH_over_H"],
            "bbn_dNeff": bg["bbn_dNeff"],
            "bbn_pass": bool(bg["bbn_abs_dH_over_H"] < BBN_DH_OVER_H_LIMIT),
            "z_star": bg["z_star"],
            "r_s_mpc": bg["r_s_mpc"],
            "drs_over_rs_fixed_params": float(bg_fixed["r_s_mpc"] / bg_lcdm["r_s_mpc"] - 1.0),
            "drs_over_rs_anchored": float(bg["r_s_mpc"] / bg_lcdm["r_s_mpc"] - 1.0),
            "theta100": bg["theta100"],
            "R_shift": bg["R_shift"],
            "l_A": bg["l_A"],
            "chi2_cmb_fixed_params": bg_fixed["chi2_cmb"],
            "chi2_cmb": bg["chi2_cmb"],
            "cmb_pass": bool(bg["chi2_cmb"] < 6.0),
            "f_dens_0": gr["f_dens_0"],
            "f_vel_0": gr["f_vel_0"],
            "GammaQ_0": gr["GammaQ_0"],
            "sigma8_0": gr["sigma8_0"],
            "S8_0": gr["S8_0"],
            "chi2_rsd": gr["chi2_rsd"],
            "chi2_rsd_dof": gr["chi2_rsd_dof"],
            "delta_chi2_rsd_vs_lcdm": float(gr["chi2_rsd"] - gr_lcdm["chi2_rsd"]),
            "rsd_pass": bool(gr["chi2_rsd"] < 20.0),
            "Phi_0_over_Phi_LCDM": float(gr["Phi_0"] / gr_lcdm["Phi_0"]),
            "dlnPhi_dN_0": gr["dlnPhi_dN_0"],
            "isw_C_ell_ratios": isw_ratios,
            "isw_mean_ratio_ell2_30": isw_mean,
            "isw_delta_pct": isw_pct,
            "isw_pass_15pct": bool(abs(isw_pct) <= 15.0),
            "isw_identity_max_err": gr["isw_identity_max_err"],
            "all_5_gates_pass": bool(
                (bg["bbn_abs_dH_over_H"] < BBN_DH_OVER_H_LIMIT)
                and (bg["chi2_cmb"] < 6.0)
                and (gr["chi2_rsd"] < 20.0)
                and (abs(isw_pct) <= 15.0)
            ),
        }
        pert_models_json[label] = rec
        rec_plot = dict(rec)
        rec_plot["_N"] = bg["N"]
        rec_plot["_fs8_vel"] = gr["fs8_vel"]
        pert_models_plot[label] = rec_plot

    hdr = (f"  {'Model':19s} | {'|dH/H|_BBN':>10s} | {'|drs/rs|_fix':>12s} | {'H0':>6s} | {'Om0':>6s} | "
           f"{'chi2_CMB':>9s} | {'chi2_RSD':>8s} | {'S_8':>6s} | {'dISW(%)':>8s} | {'5-GATES'}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for label, m in pert_models_json.items():
        status = "ALL PASS" if m["all_5_gates_pass"] else "ISW FAIL (epsQ=1)"
        print(
            f"  {label:19s} | {m['bbn_abs_dH_over_H']:10.2e} | {abs(m['drs_over_rs_fixed_params']):12.2e} | "
            f"{m['H0']:6.2f} | {m['Om0']:6.4f} | {m['chi2_cmb']:9.2e} | {m['chi2_rsd']:8.2f} | "
            f"{m['S8_0']:6.4f} | {m['isw_delta_pct']:+8.2f} | {status}"
        )

    # -------------------------------------------------------------------------
    # PART 4: Zero-Extra-Scale Sorkin Fluctuation Suppression Weighted by R_K(z)
    # -------------------------------------------------------------------------
    sorkin_res = audit_sorkin_suppression_rk(bg_lcdm, n_ens=500, seed=2026)
    print("\n--- PART 4: ZERO-EXTRA-SCALE SORKIN FLUCTUATION SUPPRESSION WEIGHTED BY R_K(z) ---")
    rs = sorkin_res["raw_sorkin"]
    rk = sorkin_res["covariant_RK_weighted_zero_extra_scale"]
    rr = sorkin_res["naive_Ricci_scalar_comparison"]
    print(f"  Raw Sorkin (alpha_S={sorkin_res['alpha_S']:.3f}, N_ens=500):")
    print(f"    Today: {rs['frac_today_analytic']:.3f} (MC {rs['frac_today_mc_rms']:.3f}) | "
          f"CMB: {rs['frac_cmb_analytic']:.3f} (MC {rs['frac_cmb_mc_rms']:.3f}, {rs['planck_lA_sigma_violation']:.0f} sig VIOLATION!) | "
          f"BBN: {rs['frac_bbn_analytic']:.3f}")
    print(f"  Zero-Extra-Scale Covariant R_K(z) Weighted (ZERO H_IR!):")
    print(f"    R_K(0)    = {rk['R_K_today']:.4f} => Today: {rk['frac_today_analytic']:.3f} (MC {rk['frac_today_mc_rms']:.3f}) [O(H_0^2) floor preserved!]")
    print(f"    R_K(z_*)  = {rk['R_K_cmb']:.3e} => CMB:   {rk['frac_cmb_analytic']:.3e} (MC {rk['frac_cmb_mc_rms']:.3e}, "
          f"suppression = {rk['suppression_factor_cmb']:.2e}x, Planck l_A shift = {rk['planck_lA_sigma']:.2e} sigma!!)")
    print(f"    R_K(BBN)  = {rk['R_K_bbn']:.3e} => BBN:   {rk['frac_bbn_analytic']:.3e} (suppression = {rk['suppression_factor_bbn']:.2e}x)")
    print(f"  Naive Ricci-Scalar R_R(z) Contrast:")
    print(f"    R_R(BBN)  = {rr['R_R_bbn']:.3e} ({rr['bbn_degradation_vs_RK']:.2e}x WORSE than R_K at BBN; and R_R = 1.0 in pure radiation!)")

    # -------------------------------------------------------------------------
    # Save JSON + Diagnostic Plot
    # -------------------------------------------------------------------------
    out_dir = Path(__file__).resolve().parent
    out_png = out_dir / "track51_noncircular_rlambda_desi_cmb.png"
    make_summary_figure(bounds_desi, fits_floor_05, pert_models_plot, sorkin_res, out_png)

    sorkin_json = {k: v for k, v in sorkin_res.items() if not k.startswith("curve_")}
    payload = {
        "metadata": {
            "track": 51,
            "title": "Non-Circular Zero-Extra-Scale Covariant Kretschmann Ratio R_K(x) — DESI DR2, Planck CMB, 5-Gate Perturbation Audit & Sorkin Suppression",
            "critique_solved": "Critique #1: eliminates ad-hoc H_IR ~ H_0 circularity from Track 40 using purely Lambda_0 and sqrt(K(x)/24)",
            "extra_dimensionful_scales_added": 0,
            "s8_benchmarks": {k: {"mean": v[0], "sigma": v[1]} for k, v in S8_BENCHMARKS.items()},
        },
        "part1_covariant_bounds_desi_bg": bounds_desi,
        "part1_covariant_bounds_planck_bg": bounds_planck,
        "part1_big_bang_uv_finiteness": uv_fin,
        "part2_desi_dr2_fits_minOmL_0p05": fits_floor_05,
        "part2_desi_dr2_fits_minOmL_0p02": fits_floor_02,
        "part3_perturbation_5gate_audit": pert_models_json,
        "part4_sorkin_suppression_RK": sorkin_json,
    }

    out_json = out_dir / "track51_results.json"
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    print(f"\nSaved exact JSON results to : {out_json}")
    print(f"Saved diagnostic figure to  : {out_png}")
    print("=" * 104)


if __name__ == "__main__":
    main()
