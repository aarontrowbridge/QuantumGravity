#!/usr/bin/env python3
"""
Track 46: Penrose's Weyl Curvature Hypothesis from Herglotz Euclidean Positivity
          and the Planckian dS_4 Entropy Floor
================================================================================
Establishes quantitatively and analytically how the Causal Herglotz Closure
(0 < eta_2* < 2, Theorems 2 & 3) provides a ghost-free, OS-positive mechanism
for Penrose's Weyl Curvature Hypothesis (WCH) and the cosmological arrow of time:

  1. Exact Gravitational Entropy Hierarchy (122+ orders of magnitude):
       - Initial UV-AS dS_4 floor (C^2 = 0):
           S_dS^min = pi / g_* = 1.7309 nats (SM + Dark U(1)_D, g_* = 1.815)
                               = 3.8500 nats (Pure 4D GR,       g_* = 0.816)
       - ACT DR6 2025 Starobinsky inflation (H_inf = 2.2e13 GeV):
           S_inf = 9.676e11 nats (~10^{12} nats)
       - CMB photons (~3.1e89 nats) & Supermassive Black Holes (~3.0e104 nats)
       - Present observable-universe max black-hole / cosmic-horizon entropy:
           S_BH^max(H_0 = 67.4 km/s/Mpc) = 2.265e122 nats
           S_BH^max(H_0 = 63.0 km/s/Mpc, Penrose) = 2.593e122 nats (~2.6e122 nats)
           S_dS(H_inf_LambdaCDM) = 3.307e122 nats
       => Penrose entropy ratio S_BH^max / S_dS^min ~ 1.3-1.9 x 10^{122}.

  2. Herglotz Euclidean Weyl-Suppression Theorem on Compact S^4 (ell = 2..50):
       On the Euclidean Hartle-Hawking 4-sphere S^4 of radius H_UV^{-1}
       (R_dS = 12 H_UV^2, C_0 = 0, Vol(S^4) = 8 pi^2 / (3 H_UV^4)), linearized
       spin-2 transverse-traceless (TT) perturbations h_{mu nu}^{TT} have exact
       Laplacian eigenvalues:
         lambda_ell = (ell(ell + 3) - 2) H_UV^2 > 0   (ell >= 2)
       exact curved-S^4 Lichnerowicz EH eigenvalues:
         lambda_ell^{EH} = ell(ell + 3) H_UV^2 > 0
       exact curved-S^4 Weyl^2 eigenvalues:
         lambda_ell^{(C^2)} = ell(ell + 1)(ell + 2)(ell + 3) H_UV^4 > 0
       and exact SO(5) TT degeneracies D_2^{S^4}(ell) = (5/6)(ell - 1)(ell + 4)(2 ell + 3)
       (and S^3 boundary graviton degeneracies D_2^{S^3}(ell) = 2(ell - 1)(ell + 3)).

       - Stelle R^2 + C^2 gravity:
           * Wrong-sign C^2 (K_Stelle^- = lambda - lambda^2 / M_g^2): STRICTLY NEGATIVE
             for all lambda_ell > M_g^2 => Euclidean action unbounded below =>
             catastrophic Weyl runaway P[C] ~ exp(+|S_E|) -> +infinity!
           * Positive-Euclidean +C^2 (K_Stelle^+ = lambda + lambda^2 / M_g^2): positive
             Euclidean action, BUT Lorentzian negative-residue spin-2 ghost violating
             Osterwalder-Schrader reflection positivity (-1/3 < 0, Theorem 3(i))!
       - Causal Herglotz Closure (0 < eta_2* < 2, Theorems 2 & 3(ii)):
           F_Herg(lambda) = (alpha_C / M_*^2) (lambda / M_*^2)^{-eta_2*/2} > 0
                          = int_0^inf [sigma_C(s) / (lambda + s)] ds > 0
           (verified against an explicit M=64 positive-weight pseudomode realization with
           zero complex ghosts on C_+!).
           K_Herg(lambda_ell) = lambda_ell + lambda_ell^2 F_Herg(lambda_ell) > lambda_ell > 0
           for EVERY ell >= 2!
           Hence P[C] = |Psi_HH[C]|^2 ~ exp(-2 S_E^{hemi}[C]) = exp(-S_E^{Herg}[C]) is
           STRICTLY Gaussian-peaked at C_{mu nu rho sigma} = 0 (conformal flatness),
           with UV mode variance
             <|h_ell^{TT}|^2> ~ K_Herg(lambda_ell)^{-1} ~ ell^{-(4 - eta_2*)}
           (strictly faster suppression than GR's ell^{-2} for all 0 < eta_2* < 2!).

  3. Exact Mode-by-Mode Spectrum (ell = 2..50), RMS Initial Weyl Ratio
     sqrt(<C^2>) / R_dS (and <C^2> / R_dS^2), and Honest UV Regularity Audit.

Outputs:
  - numerics/tracks/track46_results.json
  - numerics/tracks/track46_weyl_curvature_hypothesis_entropy.png
"""

from __future__ import annotations

import json
import math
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
PREVIEW_DIR = NUMERICS_DIR / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
SCRIPT_DIR = str(TRACKS_DIR)
for _p in (str(NUMERICS_DIR), str(TRACKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qg_pub_style import PALETTE, apply_pub_style, panel_label, style_axes

OUT_JSON = os.path.join(SCRIPT_DIR, "track46_results.json")
OUT_PNG = str(PREVIEW_DIR / "track46_weyl_curvature_hypothesis_entropy.png")

# =============================================================================
# 0. Physical Constants & Exact Paper UV Fixed Points (M_Pl = G_N^{-1/2} = 1)
# =============================================================================
M_PL_GEV = 1.220890e19       # Unreduced Planck mass [GeV]
L_PL_M = 1.616255e-35        # Planck length [m]
C_MS = 2.99792458e8          # Speed of light [m/s]
MPC_M = 3.08567758149e22     # 1 Mpc [m]

H0_PLANCK_KMS_MPC = 67.4     # Planck 2018 H_0 [km/s/Mpc]
H0_PENROSE_KMS_MPC = 63.0    # Hubble-sphere / Penrose 10^{122.4} reference
OMEGA_LAMBDA_OBS = 0.685     # Planck 2018 Omega_Lambda
H_INF_GEV = 2.2e13           # ACT DR6 2025 UV-AS Starobinsky inflation scale

BENCHMARKS = {
    "SM_plus_U1D": {
        "label": "SM + Dark $U(1)_D$",
        "g_star": 1.815,
        "eta_2_star": 1.418,
    },
    "Pure_4D_GR": {
        "label": "Pure 4D GR",
        "g_star": 0.816,
        "eta_2_star": 0.1755,
    },
}

for name, cfg in BENCHMARKS.items():
    g = cfg["g_star"]
    eta = cfg["eta_2_star"]
    cfg["M_star"] = 1.0 / math.sqrt(g)
    cfg["Z_0"] = 1.0 - eta / 4.0
    cfg["alpha_C"] = eta / (4.0 - eta)
    cfg["S_dS_min"] = math.pi / g
    cfg["uv_variance_exponent"] = 4.0 - eta
    cfg["sobolev_s_crit"] = 1.0 - 0.5 * eta


# =============================================================================
# 1. Gravitational Entropy Hierarchy (Penrose Entropy Arrow)
# =============================================================================
def compute_entropy_hierarchy():
    """Compute exact gravitational entropy ladder from Planckian dS_4 floor to today."""
    def hubble_to_S_dS(H_kms_mpc: float):
        H_si = (H_kms_mpc * 1e3) / MPC_M         # s^{-1}
        R_H_m = C_MS / H_si                      # Hubble radius [m]
        ratio = R_H_m / L_PL_M                   # H_0^{-1} / l_Pl
        S_dS = math.pi * (ratio ** 2)
        return {
            "H_kms_Mpc": H_kms_mpc,
            "H_over_MPl": 1.0 / ratio,
            "R_H_over_lPl": ratio,
            "S_nats": S_dS,
            "log10_S_nats": math.log10(S_dS),
        }

    today_planck = hubble_to_S_dS(H0_PLANCK_KMS_MPC)
    today_penrose_ref = hubble_to_S_dS(H0_PENROSE_KMS_MPC)
    future_lcdm = hubble_to_S_dS(H0_PLANCK_KMS_MPC * math.sqrt(OMEGA_LAMBDA_OBS))

    H_inf_MPl = H_INF_GEV / M_PL_GEV
    S_inf_SM = math.pi / (H_inf_MPl ** 2) + BENCHMARKS["SM_plus_U1D"]["S_dS_min"]
    S_inf_GR = math.pi / (H_inf_MPl ** 2) + BENCHMARKS["Pure_4D_GR"]["S_dS_min"]

    S_min_SM = BENCHMARKS["SM_plus_U1D"]["S_dS_min"]
    S_min_GR = BENCHMARKS["Pure_4D_GR"]["S_dS_min"]

    return {
        "S_dS_min_SM_U1D_nats": S_min_SM,
        "S_dS_min_SM_U1D_bits": S_min_SM / math.log(2.0),
        "S_dS_min_Pure_GR_nats": S_min_GR,
        "S_dS_min_Pure_GR_bits": S_min_GR / math.log(2.0),
        "inflation_ACT2025": {
            "H_inf_GeV": H_INF_GEV,
            "H_inf_over_MPl": H_inf_MPl,
            "S_inf_SM_nats": S_inf_SM,
            "log10_S_inf": math.log10(S_inf_SM),
        },
        "intermediate_epochs_reference": {
            "CMB_photons_nats": 3.1e89,
            "log10_CMB": math.log10(3.1e89),
            "SMBH_EganLineweaver_nats": 3.0e104,
            "log10_SMBH": math.log10(3.0e104),
        },
        "present_Hubble_Planck2018": today_planck,
        "present_Hubble_Penrose_2p6e122": today_penrose_ref,
        "future_LambdaCDM_dS_asymptote": future_lcdm,
        "entropy_ratios": {
            "S_today_Planck_over_S_min_SM": today_planck["S_nats"] / S_min_SM,
            "S_today_Penrose_over_S_min_SM": today_penrose_ref["S_nats"] / S_min_SM,
            "S_future_dS_over_S_min_SM": future_lcdm["S_nats"] / S_min_SM,
            "S_today_Planck_over_S_min_GR": today_planck["S_nats"] / S_min_GR,
            "log10_Penrose_phase_space_suppression": today_penrose_ref["S_nats"] / math.log(10.0),
        },
    }


# =============================================================================
# 2. Exact Continuum & M-Mode Positive-Weight Herglotz Spin-2 Operator
# =============================================================================
def F_herg_continuum(lam: np.ndarray, eta: float, alpha_C: float, M_star: float) -> np.ndarray:
    """Exact continuum Stieltjes-Herglotz Weyl form factor for 0 < eta < 2:
         F_Herg(lam) = (alpha_C / M_*^2) * (sin(pi eta / 2) / pi) * int_0^inf (s/M_*^2)^{-eta/2} / (lam + s) ds
                     = (alpha_C / M_*^2) * (lam / M_*^2)^{-eta / 2} > 0.
    Converges iff 0 < eta < 2 (Theorem 3(ii) / Lean Theorem 57).
    """
    return (alpha_C / (M_star ** 2)) * ((lam / (M_star ** 2)) ** (-0.5 * eta))


def build_pseudomode_herglotz(eta: float, alpha_C: float, M_star: float, M_modes: int = 128):
    """Explicit M-mode positive-weight discrete Herglotz realization:
         F_Herg^{(M)}(lam) = sum_{k=1}^M w_k / (lam + mu_k^2),  w_k > 0, mu_k^2 > 0.
    Uses adaptive log-grid quadrature of the exact Euler reflection integral so that
    both UV and IR tails are < 1e-3 even for small eta_2* = 0.1755, while satisfying
    exact zero-ghost Nevanlinna positivity on C_+!
    """
    # Exact Euler integral: int_0^inf s^{-eta/2} / (x + s) ds = (pi / sin(pi eta/2)) x^{-eta/2}
    # Tail error bounds:
    #   UV tail ~ (s_max / x)^{-eta/2} < 1e-3  =>  log10(s_max) >= 4 + 3.5 / (eta/2)
    #   IR tail ~ (s_min / x)^{1-eta/2} < 1e-3 =>  log10(s_min) <= -4 - 3.5 / (1 - eta/2)
    log10_smax = min(60.0, 4.0 + 3.8 / (0.5 * eta))
    log10_smin = max(-40.0, -2.0 - 3.8 / (1.0 - 0.5 * eta))
    u_edges = np.linspace(log10_smin * math.log(10.0), log10_smax * math.log(10.0), M_modes + 1)
    du = u_edges[1] - u_edges[0]
    u_mid = 0.5 * (u_edges[:-1] + u_edges[1:])
    mu2 = (M_star ** 2) * np.exp(u_mid)
    pref = alpha_C * math.sin(0.5 * math.pi * eta) / math.pi
    w = pref * np.exp((1.0 - 0.5 * eta) * u_mid) * du  # Strictly positive weights!

    def eval_F_real(lam: np.ndarray) -> np.ndarray:
        return np.sum(w[None, :] / (lam[:, None] + mu2[None, :]), axis=1)

    # Verify Nevanlinna / zero-ghost property of covariant kinetic operator H(z) = sum w_k z / (mu_k^2 - z)
    # on a dense upper-half-plane grid Im(z) > 0 (Lean Theorem 57!):
    re_g = np.linspace(-30.0, 30.0, 50) * (M_star ** 2)
    im_g = np.geomspace(1e-3, 30.0, 30) * (M_star ** 2)
    RE, IM = np.meshgrid(re_g, im_g)
    Z = (RE + 1j * IM).ravel()
    H_uhp = np.sum(w[None, :] * Z[:, None] / (mu2[None, :] - Z[:, None]), axis=1)
    G_uhp = -1.0 / H_uhp
    min_im_H = float(np.min(np.imag(H_uhp)))
    min_im_G = float(np.min(np.imag(G_uhp)))
    assert np.all(w > 0.0) and np.all(mu2 > 0.0)
    assert min_im_H > 0.0 and min_im_G > 0.0, "Herglotz Nevanlinna positivity failed!"

    return {
        "M_modes": M_modes,
        "w": w,
        "mu2": mu2,
        "eval_F_real": eval_F_real,
        "min_weight": float(np.min(w)),
        "min_im_H_uhp": min_im_H,
        "min_im_G_uhp": min_im_G,
        "zero_ghosts_verified": True,
    }


# =============================================================================
# 3. Exact S^4 Spin-2 Spectrum (ell = 2..50): Herglotz vs GR vs Stelle
# =============================================================================
def compute_s4_spectrum(cfg: dict, H_UV: float, ell_max: int = 50):
    """Compute exact mode-by-mode Euclidean action S_E(ell), mode variance <|h_ell|^2>,
    and Weyl curvature variance <C_ell^2>/R_dS^2 on compact S^4 of radius H_UV^{-1}.

    Normalization (dimensionless TT mode amplitudes a_ell with int_{S^4} sqrt(g) h_hat^2 = Vol(S^4)):
      Vol(S^4) = 8 pi^2 / (3 H_UV^4)
      S_E^{(2)}(a_ell) = (Vol(S^4) / (64 pi G_eff)) * K(lambda_ell) * a_ell^2
                       = (1 / 24) * S_Wald(H_UV) * (K(lambda_ell) / H_UV^2) * a_ell^2
    where S_Wald(H_UV) = pi / H_UV^2 + pi / g_* (exact covariant Wald entropy, Theorem 4(ii)!).
    Hartle-Hawking no-boundary probability:
      P[a_ell] = |Psi_HH[a_ell]|^2 propto exp(-2 S_E^{hemi}(a_ell)) = exp(-S_E^{(2)}(a_ell))
    => Exact Gaussian variance of mode a_ell:
      <a_ell^2> = 1 / (2 * S_E_coeff(ell)) = 12 / (S_Wald(H_UV) * (K(lambda_ell) / H_UV^2)).
    Exact volume-averaged Weyl squared per unit mode amplitude on S^4:
      C_ell^2 / a_ell^2 = (1/2) * ell(ell+1)(ell+2)(ell+3) H_UV^4,   R_dS = 12 H_UV^2
      => <C_ell^2> / R_dS^2 = [ell(ell+1)(ell+2)(ell+3) / 288] * <a_ell^2>
                            = ell(ell+1)(ell+2)(ell+3) / [24 * S_Wald(H_UV) * (K(lambda_ell) / H_UV^2)].
    """
    g = cfg["g_star"]
    eta = cfg["eta_2_star"]
    M_s = cfg["M_star"]
    alpha_C = cfg["alpha_C"]

    ells = np.arange(2, ell_max + 1, dtype=float)
    # Exact S^4 spin-2 TT eigenvalues & degeneracies:
    lam_lap = (ells * (ells + 3.0) - 2.0) * (H_UV ** 2)          # Prompt eigenvalue: (ell(ell+3) - 2) H_UV^2
    lam_EH = ells * (ells + 3.0) * (H_UV ** 2)                   # Curved-S^4 Lichnerowicz shifted: lam + 2 H^2
    lam_C2 = ells * (ells + 1.0) * (ells + 2.0) * (ells + 3.0) * (H_UV ** 4)  # Exact S^4 Weyl^2 operator
    D2_S4 = (5.0 / 6.0) * (ells - 1.0) * (ells + 4.0) * (2.0 * ells + 3.0)
    D2_S3 = 2.0 * (ells - 1.0) * (ells + 3.0)

    # Covariant Wald entropy on S^4 (strictly >= pi/g_* even as H_UV -> inf!)
    S_Wald = math.pi / (H_UV ** 2) + math.pi / g
    S_GR_bg = math.pi / (H_UV ** 2)

    # Exact continuum Herglotz form factor F_Herg(lam_lap) and M=128 pseudomode verification:
    F_cont = F_herg_continuum(lam_lap, eta, alpha_C, M_s)
    pm = build_pseudomode_herglotz(eta, alpha_C, M_s, M_modes=128)
    F_pm = pm["eval_F_real"](lam_lap)
    pm_max_rel_diff = float(np.max(np.abs(F_pm - F_cont) / F_cont))

    # Kinetic operators K(lambda_ell):
    # (1) Herglotz closure (canonical prompt form K = lam + lam^2 F_Herg(lam)):
    K_herg = lam_lap + (lam_lap ** 2) * F_cont
    # (1b) Exact curved-S^4 Lichnerowicz + Weyl form K_S4 = lam_EH + lam_C2 * F_Herg(lam_lap):
    K_herg_S4 = lam_EH + lam_C2 * F_cont
    # (2) Classical Einstein-Hilbert GR (F = 0):
    K_gr = lam_lap
    K_gr_S4 = lam_EH
    # (3) Stelle gravity with wrong-sign C^2 (ghost mass M_g = M_*): K_Stelle^- = lam - lam^2 / M_g^2
    M_g = M_s
    K_stelle_bad = lam_lap - (lam_lap ** 2) / (M_g ** 2)
    # (4) Stelle gravity with positive-Euclidean +C^2 (has Lorentzian ghost, violates OS RP by -1/3!):
    K_stelle_euclpos = lam_lap + (lam_lap ** 2) / (M_g ** 2)

    # Mode-by-mode quadratic Euclidean action coefficients S_E(ell) = S_E^{(2)}(a_ell=1):
    # (using S_Wald for Herglotz, S_GR_bg for Classical GR & Stelle)
    SE_herg = (S_Wald / 24.0) * (K_herg / (H_UV ** 2))
    SE_herg_S4 = (S_Wald / 24.0) * (K_herg_S4 / (H_UV ** 2))
    SE_gr = (S_GR_bg / 24.0) * (K_gr / (H_UV ** 2))
    SE_stelle_bad = (S_GR_bg / 24.0) * (K_stelle_bad / (H_UV ** 2))

    # Exact mode variances <a_ell^2> = 1 / (2 S_E(ell)) (only defined when S_E > 0!):
    var_herg = 0.5 / SE_herg
    var_herg_S4 = 0.5 / SE_herg_S4
    var_gr = 0.5 / SE_gr

    # Verify UV power-law slope of <a_ell^2> vs BOTH ell and exact S^4 wavenumber k_ell = sqrt(lam_lap):
    mask_uv = ells >= 20
    k_eff = np.sqrt(lam_lap)
    slope_var_herg = float(np.polyfit(np.log(ells[mask_uv]), np.log(var_herg[mask_uv]), 1)[0])
    slope_var_gr = float(np.polyfit(np.log(ells[mask_uv]), np.log(var_gr[mask_uv]), 1)[0])
    slope_var_herg_k = float(np.polyfit(np.log(k_eff[mask_uv]), np.log(var_herg[mask_uv]), 1)[0])
    slope_var_gr_k = float(np.polyfit(np.log(k_eff[mask_uv]), np.log(var_gr[mask_uv]), 1)[0])

    # Single-mode Weyl ratio <C_ell^2> / R_dS^2 (R_dS = 12 H_UV^2 => R_dS^2 = 144 H_UV^4):
    # Using exact curved-S^4 Weyl eigenvalue (1/2) ell(ell+1)(ell+2)(ell+3) H_UV^4 / (144 H_UV^4):
    weyl_geom_factor = (ells * (ells + 1.0) * (ells + 2.0) * (ells + 3.0)) / 288.0
    C2_over_RdS2_mode_herg = weyl_geom_factor * var_herg_S4
    C2_over_RdS2_mode_gr = weyl_geom_factor * var_gr

    # Mode-by-mode suppression factor of Herglotz relative to GR:
    suppression_ratio_ell = var_herg / var_gr  # = (S_GR_bg / S_Wald) / (1 + lam F_Herg) < 1

    # Smeared total RMS Weyl ratio over all 2-polarization S^3 boundary modes ell = 2..50:
    # Horizon-scale Gaussian smearing W_ell = exp(-lambda_ell / Lambda_sm^2) at Lambda_sm = sqrt(lambda_2)
    # AND UV-cutoff smearing at Lambda_sm = 3 * M_* (plus quadrupole ell=2 alone, single-mode & 10-mode sum).
    def smeared_weyl_rms(Lambda_sm: float):
        W = np.exp(-lam_lap / (Lambda_sm ** 2))
        tot_herg = float(np.sum(D2_S3 * W * C2_over_RdS2_mode_herg))
        tot_gr = float(np.sum(D2_S3 * W * C2_over_RdS2_mode_gr))
        return {
            "Lambda_sm_over_HUV": Lambda_sm / H_UV,
            "C2_over_RdS2_herg": tot_herg,
            "rms_C_over_RdS_herg": math.sqrt(tot_herg),
            "C2_over_RdS2_gr": tot_gr,
            "rms_C_over_RdS_gr": math.sqrt(tot_gr),
            "rms_suppression_factor_GR_over_Herg": math.sqrt(tot_gr / tot_herg),
        }

    # Check S^3 metric perturbation variance sum sum_{ell=2}^{50} D2_S3(ell) <a_ell^2>:
    metric_var_sum_herg_50 = float(np.sum(D2_S3 * var_herg))
    metric_var_sum_gr_50 = float(np.sum(D2_S3 * var_gr))

    # Count how many modes ell in [2, 50] are unstable (S_E < 0) in Stelle wrong-sign C^2 vs Herglotz:
    n_stelle_unstable = int(np.sum(SE_stelle_bad < 0.0))
    n_herg_unstable = int(np.sum(SE_herg <= 0.0))
    first_stelle_unstable_ell = int(ells[np.argmax(SE_stelle_bad < 0.0)]) if n_stelle_unstable > 0 else None

    # Hartle-Hawking probability suppression for a macroscopic O(1) Weyl fluctuation
    # (sqrt(C^2) / R_dS = 1 at quadrupole ell = 2 => a_2^2 = 288 / 120 = 2.4):
    a2_sq_unit_weyl = 288.0 / (2.0 * 3.0 * 4.0 * 5.0)  # = 2.4
    log10_P_unit_weyl_herg = -SE_herg_S4[0] * a2_sq_unit_weyl / math.log(10.0)
    log10_P_unit_weyl_gr = -SE_gr[0] * a2_sq_unit_weyl / math.log(10.0)

    return {
        "H_UV_MPl": H_UV,
        "H_UV_over_Mstar": H_UV / M_s,
        "S_Wald_nats": S_Wald,
        "S_GR_bg_nats": S_GR_bg,
        "pseudomode_M128_max_rel_diff": pm_max_rel_diff,
        "pseudomode_min_im_H_uhp": pm["min_im_H_uhp"],
        "pseudomode_min_im_G_uhp": pm["min_im_G_uhp"],
        "min_SE_herg_ell2_to_50": float(np.min(SE_herg)),
        "max_SE_herg_ell2_to_50": float(np.max(SE_herg)),
        "min_SE_stelle_bad_ell2_to_50": float(np.min(SE_stelle_bad)),
        "n_herg_unstable_modes": n_herg_unstable,
        "n_stelle_unstable_modes": n_stelle_unstable,
        "first_stelle_unstable_ell": first_stelle_unstable_ell,
        "uv_variance_slope_herg_ell20_50": slope_var_herg,
        "uv_variance_slope_herg_k_eff_ell20_50": slope_var_herg_k,
        "uv_variance_slope_exact_asymptotic": -(4.0 - eta),
        "uv_variance_slope_gr_ell20_50": slope_var_gr,
        "uv_variance_slope_gr_k_eff_ell20_50": slope_var_gr_k,
        "quadrupole_ell2": {
            "SE_herg": float(SE_herg[0]),
            "SE_herg_S4": float(SE_herg_S4[0]),
            "SE_gr": float(SE_gr[0]),
            "SE_stelle_bad": float(SE_stelle_bad[0]),
            "var_a2_herg": float(var_herg[0]),
            "var_a2_gr": float(var_gr[0]),
            "C2_over_RdS2_single_mode_herg": float(C2_over_RdS2_mode_herg[0]),
            "rms_C_over_RdS_single_mode_herg": float(math.sqrt(C2_over_RdS2_mode_herg[0])),
            "C2_over_RdS2_single_mode_gr": float(C2_over_RdS2_mode_gr[0]),
            "rms_C_over_RdS_single_mode_gr": float(math.sqrt(C2_over_RdS2_mode_gr[0])),
            "log10_P_ratio_at_C_equals_RdS_herg": float(log10_P_unit_weyl_herg),
            "log10_P_ratio_at_C_equals_RdS_gr": float(log10_P_unit_weyl_gr),
        },
        "ell50_mode": {
            "SE_herg": float(SE_herg[-1]),
            "SE_gr": float(SE_gr[-1]),
            "SE_stelle_bad": float(SE_stelle_bad[-1]),
            "var_ratio_herg_over_gr": float(suppression_ratio_ell[-1]),
            "suppression_factor_gr_over_herg": float(1.0 / suppression_ratio_ell[-1]),
        },
        "smeared_horizon_scale": smeared_weyl_rms(math.sqrt(lam_lap[0])),
        "smeared_Mstar_scale": smeared_weyl_rms(M_s),
        "S3_metric_variance_sum_ell2_50_herg": metric_var_sum_herg_50,
        "S3_metric_variance_sum_ell2_50_gr": metric_var_sum_gr_50,
        "arrays": {
            "ells": ells,
            "lam_lap": lam_lap,
            "SE_herg": SE_herg,
            "SE_herg_S4": SE_herg_S4,
            "SE_gr": SE_gr,
            "SE_stelle_bad": SE_stelle_bad,
            "var_herg": var_herg,
            "var_gr": var_gr,
            "C2_over_RdS2_mode_herg": C2_over_RdS2_mode_herg,
            "C2_over_RdS2_mode_gr": C2_over_RdS2_mode_gr,
            "suppression_ratio_ell": suppression_ratio_ell,
        },
    }


# =============================================================================
# 4. Run Full Analysis, Save JSON & Publication Figure
# =============================================================================
def main():
    entropy_ladder = compute_entropy_hierarchy()

    # Evaluate S^4 spectrum at TWO key physical curvature scales for both fixed points:
    #   Scale 1 (UV Planckian dS_4): H_UV = 0.5 * M_* (so ell=2 sits near M_*, ell=2..50 probes deep UV!)
    #           AND also H_UV = M_* (full Planckian UV fixed point!)
    #   Scale 2 (ACT DR6 2025 Inflationary dS_4): H_inf = 2.2e13 GeV = 1.802e-6 M_Pl
    H_inf_MPl = H_INF_GEV / M_PL_GEV

    spectra = {}
    for key, cfg in BENCHMARKS.items():
        spectra[key] = {
            "UV_fixed_point_H_eq_Mstar": compute_s4_spectrum(cfg, cfg["M_star"], ell_max=50),
            "UV_subPlanck_H_eq_0p25Mstar": compute_s4_spectrum(cfg, 0.25 * cfg["M_star"], ell_max=50),
            "Inflation_ACT2025_H_inf": compute_s4_spectrum(cfg, H_inf_MPl, ell_max=50),
        }

    # Build clean JSON summary (omit raw numpy arrays, keep compact table for selected ells)
    selected_ells = [2, 3, 5, 10, 20, 35, 50]
    def summarize_spec(sp: dict):
        out = {k: v for k, v in sp.items() if k != "arrays"}
        arr = sp["arrays"]
        table = []
        for l_val in selected_ells:
            idx = l_val - 2
            table.append({
                "ell": l_val,
                "lam_over_HUV2": float(arr["lam_lap"][idx] / (sp["H_UV_MPl"] ** 2)),
                "SE_herg": float(arr["SE_herg"][idx]),
                "SE_gr": float(arr["SE_gr"][idx]),
                "SE_stelle_bad": float(arr["SE_stelle_bad"][idx]),
                "var_herg": float(arr["var_herg"][idx]),
                "var_gr": float(arr["var_gr"][idx]),
                "C2_over_RdS2_mode_herg": float(arr["C2_over_RdS2_mode_herg"][idx]),
                "C2_over_RdS2_mode_gr": float(arr["C2_over_RdS2_mode_gr"][idx]),
            })
        out["selected_modes_table"] = table
        return out

    results = {
        "track": 46,
        "title": "Penrose's Weyl Curvature Hypothesis from Herglotz Euclidean Positivity & Planckian dS_4 Entropy Floor",
        "units": "Unreduced Planck units: M_Pl = G_N^{-1/2} = 1, G_N = 1",
        "benchmarks": {
            k: {
                "g_star": v["g_star"],
                "eta_2_star": v["eta_2_star"],
                "M_star_MPl": v["M_star"],
                "Z_0": v["Z_0"],
                "alpha_C": v["alpha_C"],
                "S_dS_min_nats": v["S_dS_min"],
                "uv_variance_exponent_4_minus_eta2": v["uv_variance_exponent"],
                "sobolev_s_crit_1_minus_eta2_over_2": v["sobolev_s_crit"],
            }
            for k, v in BENCHMARKS.items()
        },
        "gravitational_entropy_hierarchy": entropy_ladder,
        "s4_weyl_suppression_spectra": {
            k: {sk: summarize_spec(sv) for sk, sv in d.items()}
            for k, d in spectra.items()
        },
        "honest_caveats": [
            (
                "Pointwise vs smeared UV convergence: While every individual spin-2 mode variance "
                "<|h_ell^{TT}|^2> ~ ell^{-(4 - eta_2*)} decays strictly faster than GR's ell^{-2} "
                "(for all 0 < eta_2* < 2) and yields 4D Sobolev tightness in H^s for all s < 1 - eta_2*/2 "
                "(Theorem 3(iv)), the un-smeared pointwise sum sum_{ell>=2} D_2^{S^3}(ell) <|h_ell|^2> ~ sum ell^{-(2-eta_2*)} "
                "converges without cutoff iff eta_2* < 1 (satisfied by Pure 4D GR eta_2* = 0.1755, "
                "whereas SM+U(1)_D eta_2* = 1.418 requires horizon/UV smearing for pointwise C^2). "
                "Likewise, raw pointwise <C^2(x)> requires smearing at the UV/horizon scale in any 4D QFT."
            ),
            (
                "Stelle sign dichotomy: Wrong-sign C^2 (K = lam - lam^2/M_g^2) makes S_E unbounded below "
                "(catastrophic Weyl runaway for all lam_ell > M_g^2), whereas positive-Euclidean +C^2 "
                "(K = lam + lam^2/M_g^2) suppresses Euclidean Weyl modes ONLY at the cost of a "
                "unitarity-violating Lorentzian spin-2 ghost failing OS reflection positivity (-1/3 < 0). "
                "Herglotz closure uniquely achieves BOTH Euclidean Weyl positivity AND Lorentzian ghost freedom."
            ),
            (
                "Conformal-factor instability on S^4: In unrestricted metric variables, the Euclidean "
                "conformal mode has the wrong kinetic sign (Gibbons-Hawking-Perry). In our framework "
                "(Theorem 3(ii)), exponential unimodular parameterization g = exp(kappa h) (det g = 1) "
                "eliminates conformal-factor runaway identically, leaving spin-2 TT Weyl modes as the "
                "only dynamical gravitational perturbations on S^4."
            ),
        ],
        "lean4_ready_algebraic_inequalities": [
            {
                "id": "T46_1_s4_spin2_eigenvalue_positivity",
                "statement": (
                    "For all natural numbers ell >= 2 and H_UV > 0: "
                    "lambda_ell = (ell*(ell + 3) - 2) * H_UV^2 >= 8 * H_UV^2 > 0, "
                    "lambda_ell^{EH} = ell*(ell + 3) * H_UV^2 >= 10 * H_UV^2 > 0, and "
                    "lambda_ell^{(C^2)} = ell*(ell + 1)*(ell + 2)*(ell + 3) * H_UV^4 >= 120 * H_UV^4 > 0."
                ),
            },
            {
                "id": "T46_2_herglotz_strict_weyl_dominance_over_gr",
                "statement": (
                    "For w_k >= 0 (not all zero), mu_k^2 > 0, and any lambda > 0: "
                    "F_Herg(lambda) = sum_k w_k / (lambda + mu_k^2) > 0, hence "
                    "K_Herg(lambda) = lambda + lambda^2 * F_Herg(lambda) > lambda > 0 strictly, "
                    "so S_E^{Herg}(ell) > S_E^{GR}(ell) > 0 and Var_{Herg}(ell) < Var_{GR}(ell) for all ell >= 2."
                ),
            },
            {
                "id": "T46_3_stelle_unbounded_below_instability",
                "statement": (
                    "For any ghost mass M_g > 0 and any mode with lambda_ell > M_g^2: "
                    "K_Stelle^-(lambda_ell) = lambda_ell - lambda_ell^2 / M_g^2 = lambda_ell * (1 - lambda_ell / M_g^2) < 0, "
                    "and as ell -> infinity, K_Stelle^-(lambda_ell) -> -infinity (Euclidean action unbounded below)."
                ),
            },
            {
                "id": "T46_4_gaussian_peak_at_zero_weyl",
                "statement": (
                    "For any S_E > 0 and any nonzero mode amplitude a != 0: "
                    "P(a) / P(0) = exp(-S_E * a^2) < 1 = P(0) / P(0), with unique global maximum at a = 0 (C = 0)."
                ),
            },
            {
                "id": "T46_5_entropy_arrow_hierarchy",
                "statement": (
                    "For 0 < H_0 < H_inf and g_* > 0: "
                    "S_dS^{min} = pi / g_* < S_Wald(H_inf) = pi/H_inf^2 + pi/g_* < S_Wald(H_0) = pi/H_0^2 + pi/g_*, "
                    "establishing the strict monotonic entropy arrow from the conformally flat UV floor."
                ),
            },
            {
                "id": "T46_6_uv_variance_exponent_bounds",
                "statement": (
                    "For 0 < eta_2* < 2: 2 < 4 - eta_2* < 4, so the Herglotz UV mode variance exponent "
                    "-(4 - eta_2*) is strictly steeper than Einstein-Hilbert (-2) across the entire Herglotz window."
                ),
            },
        ],
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # =========================================================================
    # 5. Console Audit Report
    # =========================================================================
    print("=" * 96)
    print("TRACK 46: PENROSE WEYL CURVATURE HYPOTHESIS & PLANCKIAN dS_4 ENTROPY FLOOR")
    print("=" * 96)
    print("[1] Exact Gravitational Entropy Arrow:")
    print(f"    UV-AS dS_4 floor (SM + U(1)_D, g_*=1.815) : S_dS^min = {entropy_ladder['S_dS_min_SM_U1D_nats']:.4f} nats "
          f"({entropy_ladder['S_dS_min_SM_U1D_bits']:.3f} bits), C^2 = 0")
    print(f"    UV-AS dS_4 floor (Pure 4D GR,  g_*=0.816) : S_dS^min = {entropy_ladder['S_dS_min_Pure_GR_nats']:.4f} nats "
          f"({entropy_ladder['S_dS_min_Pure_GR_bits']:.3f} bits), C^2 = 0")
    print(f"    ACT DR6 2025 Starobinsky Inflation        : S_inf    = {entropy_ladder['inflation_ACT2025']['S_inf_SM_nats']:.3e} nats "
          f"(log10 = {entropy_ladder['inflation_ACT2025']['log10_S_inf']:.2f})")
    print(f"    Present Max BH/Horizon (H_0 = 67.4)       : S_today  = {entropy_ladder['present_Hubble_Planck2018']['S_nats']:.3e} nats "
          f"(log10 = {entropy_ladder['present_Hubble_Planck2018']['log10_S_nats']:.2f})")
    print(f"    Present Max BH/Horizon (Penrose H_0=63)   : S_today  = {entropy_ladder['present_Hubble_Penrose_2p6e122']['S_nats']:.3e} nats "
          f"(ratio to S_min_SM = {entropy_ladder['entropy_ratios']['S_today_Penrose_over_S_min_SM']:.3e})")
    print(f"    Future LambdaCDM dS Asymptote             : S_fut    = {entropy_ladder['future_LambdaCDM_dS_asymptote']['S_nats']:.3e} nats")

    for key in ("SM_plus_U1D", "Pure_4D_GR"):
        sp_uv = spectra[key]["UV_fixed_point_H_eq_Mstar"]
        sp_sub = spectra[key]["UV_subPlanck_H_eq_0p25Mstar"]
        sp_inf = spectra[key]["Inflation_ACT2025_H_inf"]
        cfg = BENCHMARKS[key]
        print("-" * 96)
        print(f"[{key}] g_* = {cfg['g_star']:.3f}, eta_2* = {cfg['eta_2_star']:.4f}, "
              f"M_* = {cfg['M_star']:.4f} M_Pl, alpha_C = {cfg['alpha_C']:.4f}")
        print(f"  M=128 positive-weight pseudomode vs exact continuum max rel diff = {sp_uv['pseudomode_M128_max_rel_diff']:.2e}, "
              f"min Im H(C_+) = {sp_uv['pseudomode_min_im_H_uhp']:.2e} > 0, min Im G(C_+) = {sp_uv['pseudomode_min_im_G_uhp']:.2e} > 0 [0 GHOSTS!]")
        print(f"  At UV S^4 (H_UV = M_* = {cfg['M_star']:.4f} M_Pl, S_Wald = {sp_uv['S_Wald_nats']:.3f} nats):")
        print(f"    Herglotz S_E(ell=2..50): min = {sp_uv['min_SE_herg_ell2_to_50']:.3f} > 0, "
              f"max = {sp_uv['max_SE_herg_ell2_to_50']:.3e} (0/49 unstable modes!)")
        print(f"    Stelle^- S_E(ell=2..50): min = {sp_uv['min_SE_stelle_bad_ell2_to_50']:.3e} < 0 "
              f"({sp_uv['n_stelle_unstable_modes']}/49 UNSTABLE RUNAWAY MODES, starting at ell={sp_uv['first_stelle_unstable_ell']}!)")
        print(f"    UV variance slope (ell=20..50): vs k_ell = {sp_uv['uv_variance_slope_herg_k_eff_ell20_50']:.4f} "
              f"(exact -(4-eta_2*) = {sp_uv['uv_variance_slope_exact_asymptotic']:.4f}; GR vs k_ell = {sp_uv['uv_variance_slope_gr_k_eff_ell20_50']:.4f})")
        print(f"    ell=50 variance suppression GR/Herg = {sp_uv['ell50_mode']['suppression_factor_gr_over_herg']:.2f}x")
        print(f"    Quadrupole (ell=2) RMS Weyl sqrt(<C^2>)/R_dS: Herglotz = {sp_uv['quadrupole_ell2']['rms_C_over_RdS_single_mode_herg']:.4f} "
              f"vs GR = {sp_uv['quadrupole_ell2']['rms_C_over_RdS_single_mode_gr']:.4f}")
        print(f"    Horizon-smeared total RMS Weyl sqrt(<C^2>)/R_dS: Herglotz = {sp_uv['smeared_horizon_scale']['rms_C_over_RdS_herg']:.4f} "
              f"vs GR = {sp_uv['smeared_horizon_scale']['rms_C_over_RdS_gr']:.4f} "
              f"({sp_uv['smeared_horizon_scale']['rms_suppression_factor_GR_over_Herg']:.2f}x suppression)")
        print(f"    Sub-Planck UV S^4 (H_UV = 0.25 M_*): Stelle unstable for {sp_sub['n_stelle_unstable_modes']}/49 modes (ell >= {sp_sub['first_stelle_unstable_ell']}); "
              f"Herglotz 0/49 unstable; horizon-smeared RMS Weyl = {sp_sub['smeared_horizon_scale']['rms_C_over_RdS_herg']:.4f}")
        print(f"  At ACT DR6 Inflation S^4 (H_inf = 1.80e-6 M_Pl, S_Wald = {sp_inf['S_Wald_nats']:.3e} nats):")
        print(f"    Quadrupole RMS Weyl sqrt(<C_2^2>)/R_dS = {sp_inf['quadrupole_ell2']['rms_C_over_RdS_single_mode_herg']:.3e} "
              f"(<C_2^2>/R_dS^2 = {sp_inf['quadrupole_ell2']['C2_over_RdS2_single_mode_herg']:.3e})")
        print(f"    P[C_2 = R_dS] / P[0] = 10^({sp_inf['quadrupole_ell2']['log10_P_ratio_at_C_equals_RdS_herg']:.3e}) [exponentially locked to C = 0!]")

    # =========================================================================
    # 6. Publication-Grade 4-Panel Figure
    # =========================================================================
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), dpi=220)
    (ax1, ax2), (ax3, ax4) = axes

    sm_uv = spectra["SM_plus_U1D"]["UV_fixed_point_H_eq_Mstar"]
    gr_uv = spectra["Pure_4D_GR"]["UV_fixed_point_H_eq_Mstar"]
    ells = sm_uv["arrays"]["ells"]

    # Panel (a): Mode-by-mode Euclidean Action S_E(ell) on S^4 (Herglotz > 0 vs Stelle Runaway < 0!)
    ax1.plot(ells, sm_uv["arrays"]["SE_herg"], color=PALETTE["teal"], lw=2.3,
             label=r"Herglotz SM+$U(1)_D$ ($S_E > 0\;\forall\ell\geq 2$, 0 ghosts)")
    ax1.plot(ells, gr_uv["arrays"]["SE_herg"], color=PALETTE["navy"], lw=2.0, ls="-.",
             label=r"Herglotz Pure 4D GR ($S_E > 0\;\forall\ell\geq 2$, 0 ghosts)")
    ax1.plot(ells, sm_uv["arrays"]["SE_gr"], color=PALETTE["slate"], lw=1.6, ls="--",
             label=r"Classical GR ($S_E^{\mathrm{GR}} \propto \ell^2$)")
    ax1.plot(ells, sm_uv["arrays"]["SE_stelle_bad"], color=PALETTE["crimson"], lw=2.1,
             label=r"Stelle wrong-sign $C^2$ ($S_E < 0$: unbounded runaway!)")
    ax1.axhline(0.0, color=PALETTE["ink"], lw=0.8, alpha=0.6)
    ax1.set_yscale("symlog", linthresh=10.0)
    ax1.set_xlim(2, 50)
    ax1.set_xlabel(r"Spin-2 TT angular momentum $\ell$ on Euclidean $S^4$ ($H_{\mathrm{UV}} = M_*$)")
    ax1.set_ylabel(r"Euclidean mode action $S_E(\ell)$ (nats)")
    panel_label(ax1, "a", r"Euclidean Spin-2 Action on $S^4$: Herglotz Positivity vs. Stelle Runaway")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=6.7)
    style_axes(ax1)
    ax1.text(0.04, 0.06,
             r"Stelle $C^2$: $S_E < 0$ for all 49/49 modes"
             "\n"
             r"$\Rightarrow P[C] \propto e^{+|S_E|} \to \infty$ (Weyl blowup!)",
             transform=ax1.transAxes, fontsize=7.0, color=PALETTE["crimson"],
             bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["rose"], ec=PALETTE["crimson"], alpha=0.92))

    # Panel (b): UV Spin-2 Mode Variance <|h_ell|^2> ~ ell^{-(4 - eta_2*)}
    ax2.loglog(ells, sm_uv["arrays"]["var_gr"], color=PALETTE["slate"], ls="--", lw=1.7,
               label=r"Classical GR: $\langle|h_\ell^{\mathrm{TT}}|^2\rangle \propto \ell^{-2.00}$")
    ax2.loglog(ells, sm_uv["arrays"]["var_herg"], color=PALETTE["teal"], lw=2.3,
               label=r"Herglotz SM+$U(1)_D$: $\propto \ell^{-2.58}$ ($4-\eta_2^*=2.582$)")
    ax2.loglog(ells, gr_uv["arrays"]["var_herg"], color=PALETTE["navy"], ls="-.", lw=2.1,
               label=r"Herglotz Pure 4D GR: $\propto \ell^{-3.82}$ ($4-\eta_2^*=3.825$)")
    ax2.set_xlim(2, 50)
    ax2.set_xlabel(r"Spin-2 angular momentum $\ell$ on $S^4$")
    ax2.set_ylabel(r"Mode variance $\langle |a_\ell^{\mathrm{TT}}|^2 \rangle$")
    panel_label(ax2, "b", r"UV Spin-2 Variance Suppression $\propto \ell^{-(4 - \eta_2^*)}$")
    ax2.legend(loc="lower left", fontsize=7.0)
    style_axes(ax2)
    ax2.text(0.55, 0.78,
             r"At $\ell = 50$ ($H_{\mathrm{UV}} = M_*$):"
             "\n"
             f"SM+$U(1)_D$: {sm_uv['ell50_mode']['suppression_factor_gr_over_herg']:.1f}$\\times$ vs GR\n"
             f"Pure 4D GR: {gr_uv['ell50_mode']['suppression_factor_gr_over_herg']:.0f}$\\times$ vs GR",
             transform=ax2.transAxes, fontsize=7.3, color=PALETTE["navy"],
             bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["ice"], ec=PALETTE["navy"], alpha=0.92))

    # Panel (c): Hartle-Hawking Probability Distribution P[C] Peak at C = 0 (Weyl Curvature Hypothesis)
    c_ratio = np.linspace(-1.5, 1.5, 400)  # Signed Weyl amplitude sqrt(C_2^2) / R_dS
    a2_sq = (288.0 / 120.0) * (c_ratio ** 2)
    P_sm = np.exp(-sm_uv["quadrupole_ell2"]["SE_herg_S4"] * a2_sq)
    P_gr_herg = np.exp(-gr_uv["quadrupole_ell2"]["SE_herg_S4"] * a2_sq)
    P_cl = np.exp(-sm_uv["quadrupole_ell2"]["SE_gr"] * a2_sq)
    # Show Stelle inverted runaway (clipped for plotting):
    P_st = np.exp(np.minimum(-sm_uv["quadrupole_ell2"]["SE_stelle_bad"] * a2_sq, 1.2))

    ax3.plot(c_ratio, P_sm, color=PALETTE["teal"], lw=2.4,
             label=r"Herglotz SM+$U(1)_D$ (sharp peak at $C = 0$)")
    ax3.plot(c_ratio, P_gr_herg, color=PALETTE["navy"], lw=2.0, ls="-.",
             label=r"Herglotz Pure 4D GR (sharp peak at $C = 0$)")
    ax3.plot(c_ratio, P_cl, color=PALETTE["slate"], lw=1.7, ls="--",
             label=r"Classical GR (broader quadrupole distribution)")
    ax3.plot(c_ratio, P_st, color=PALETTE["crimson"], lw=1.8, ls=":",
             label=r"Stelle wrong-sign $C^2$ (runaway $P \to \infty$!)")
    ax3.axvline(0.0, color=PALETTE["ink"], lw=0.7, ls=":", alpha=0.5)
    ax3.set_xlim(-1.4, 1.4)
    ax3.set_ylim(0.0, 1.35)
    ax3.set_xlabel(r"Initial quadrupole Weyl ratio $C_2 / R_{\mathrm{dS}}$ ($H_{\mathrm{UV}} = M_*$)")
    ax3.set_ylabel(r"Hartle--Hawking probability $P[C_2] / P[0]$")
    panel_label(ax3, "c", "No-Boundary Probability Peaked at Conformal Flatness ($C = 0$)")
    ax3.legend(loc="upper right", fontsize=6.8)
    style_axes(ax3)
    ax3.text(0.03, 0.72,
             "Penrose WCH:\n"
             r"$P[C] = |\Psi_{\mathrm{HH}}|^2 \propto e^{-S_E^{\mathrm{Herg}}[C]}$"
             "\n"
             r"Unique global max at $C = 0$!",
             transform=ax3.transAxes, fontsize=7.2, color=PALETTE["teal"], fontweight="semibold",
             bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["mint"], ec=PALETTE["teal"], alpha=0.92))

    # Panel (d): Exact Gravitational Entropy Arrow (122+ Orders of Magnitude)
    epochs = [
        "UV-AS $\\mathrm{dS}_4$\nSM+$U(1)_D$\n($C^2=0$)",
        "UV-AS $\\mathrm{dS}_4$\nPure GR\n($C^2=0$)",
        "ACT-25\nInflation\n($H_{\\mathrm{inf}}$)",
        "CMB\nPhotons\n(today)",
        "SMBHs\n(today)",
        "Max BH /\nHorizon\n($H_0$)",
    ]
    logS_vals = [
        math.log10(entropy_ladder["S_dS_min_SM_U1D_nats"]),
        math.log10(entropy_ladder["S_dS_min_Pure_GR_nats"]),
        entropy_ladder["inflation_ACT2025"]["log10_S_inf"],
        entropy_ladder["intermediate_epochs_reference"]["log10_CMB"],
        entropy_ladder["intermediate_epochs_reference"]["log10_SMBH"],
        entropy_ladder["present_Hubble_Penrose_2p6e122"]["log10_S_nats"],
    ]
    bar_colors = [
        PALETTE["teal"],
        PALETTE["navy"],
        PALETTE["sky"],
        PALETTE["amber"],
        PALETTE["plum"],
        PALETTE["crimson"],
    ]
    x_pos = np.arange(len(epochs))
    bars = ax4.bar(x_pos, logS_vals, color=bar_colors, edgecolor=PALETTE["ink"], linewidth=0.7, width=0.62)
    for rect, val in zip(bars, logS_vals):
        lbl = f"$10^{{{val:.1f}}}$" if val > 2.0 else f"{10**val:.2f}"
        ax4.text(rect.get_x() + rect.get_width() / 2.0, val + 2.5, lbl,
                 ha="center", va="bottom", fontsize=7.1, fontweight="semibold", color=PALETTE["ink"])
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(epochs, fontsize=7.0)
    ax4.set_ylim(0, 140)
    ax4.set_ylabel(r"Gravitational entropy $\log_{10}(S / \mathrm{nats})$")
    panel_label(ax4, "d", r"Cosmological Entropy Arrow: $S_{\mathrm{dS}}^{\min} = 1.73 \ll 10^{122}$ nats")
    style_axes(ax4)
    ax4.annotate(r"122-decade arrow of time" "\n" r"(Penrose $10^{123}$ ratio)",
                 xy=(4.8, 118), xytext=(0.4, 108), fontsize=7.4, color=PALETTE["ink"], fontweight="semibold",
                 bbox=dict(boxstyle="round,pad=0.26", fc=PALETTE["sand"], ec=PALETTE["amber"], alpha=0.93),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=1.2))

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("=" * 96)
    print(f"SAVED JSON: {OUT_JSON}")
    print(f"SAVED PNG : {OUT_PNG}")


if __name__ == "__main__":
    main()
