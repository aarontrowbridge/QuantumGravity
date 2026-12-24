#!/usr/bin/env python3
"""
Track 31: Microscopic 4D Black-Hole Logarithmic Entropy (Sen 1-Loop + Carlip Cardy)
          & Zero-Parameter Matching to the Covariant Herglotz Regular BH (Thm. 5.4)
===================================================================================
Computes exact 4D Schwarzschild 1-loop logarithmic entropy corrections (Sen 2012,
arXiv:1205.0971 / JHEP 04 (2013) 156):

  c_log^{Sen}(n_S, n_F, n_V) = (424 + 2 n_S + 7 n_F - 26 n_V) / 180   (canonical / local)
  c_log^{micro}(n_S, n_F, n_V) = c_log^{Sen} - 3/2                    (SO(3) zero-mode microcanonical)

across all physical 4D particle spectra:
  1. Pure 4D GR (0, 0, 0):                 +106/45 = +2.3556  (micro: +77/90 = +0.8556)
  2. SM IR (0, 0, 1, photon):              +199/90 = +2.2111  (micro: +32/45 = +0.7111)
  3. SM + massless Dark U(1)_D (0, 0, 2):   +31/15 = +2.0667  (micro: +17/30 = +0.5667)
  4. Full UV SM + Dark U(1)_D (4,22.5,13): +503/360 = +1.3972 > 0! (micro: -37/360 = -0.1028)
  5. Contrast with Loop Quantum Gravity (LQG): c_log = -3/2 (-1.5000) and -1/2 (-0.5000) < 0.

Matches the exact covariant variational regular black hole logarithmic entropy (Track 20, Thm. 5.3):
  c_log^{cov} = 2 pi ell^2 / G_N = c_log^{Sen}
with ZERO free parameters to determine:
  - ell_Sen / ell_Pl = sqrt(c_log^{Sen} / (2 pi))
  - r_crit^{Sen} = sqrt(3) ell_Sen,  M_crit^{Sen} = (3 sqrt(3) / 4) ell_Sen M_Pl
  - T_{H,max}^{Sen} = 1 / (18 pi ell_Sen) M_Pl,  K(0)^{Sen} = 24 / ell_Sen^4 M_Pl^4
  - Exact First-Law covariant remnant entropy:
      S_rem^{Sen} = S_cov(r_crit) = pi ell_Sen^2 (5/2 + 2 ln 2) = (c_log^{Sen}/2)(5/2 + 2 ln 2)
  - Remnant Hilbert-space dimension: dim H_rem = exp(S_rem^{Sen})
  - Carlip Cardy horizon microstate entropy:
      S_Cardy(M) = A_+ / (4 G_N) + c_log^{Sen} ln(A_+ / (4 pi ell_Sen^2))
    compared against S_cov(M) across M / M_Pl in [1, 10^4].
"""

from __future__ import annotations

from fractions import Fraction
import numpy as np


def sen_c_log_exact(n_S: float, n_F: float, n_V: float) -> tuple[float, float, Fraction, Fraction]:
    """Exact Sen (2012) canonical/local and SO(3)-subtracted microcanonical c_log."""
    num = Fraction(424) + Fraction(2) * Fraction(n_S).limit_denominator(10) \
        + Fraction(7) * Fraction(n_F).limit_denominator(10) \
        - Fraction(26) * Fraction(n_V).limit_denominator(10)
    c_sen_frac = num / Fraction(180)
    c_micro_frac = c_sen_frac - Fraction(3, 2)
    return float(c_sen_frac), float(c_micro_frac), c_sen_frac, c_micro_frac


def solve_r_plus_hayward(M: float, ell: float) -> float:
    """Exact outer horizon radius r_+ solving r^3 - 2 M r^2 + 2 M ell^2 = 0 (Track 20)."""
    roots = np.roots([1.0, -2.0 * M, 0.0, 2.0 * M * (ell ** 2)])
    real_pos = [float(rt.real) for rt in roots if abs(rt.imag) < 1e-10 and rt.real > ell]
    if not real_pos:
        return np.nan
    return max(real_pos)


def covariant_entropy_from_rplus(r_plus: np.ndarray | float, ell: float):
    """Exact Track 20 First-Law covariant entropy S_cov(r_+) in Planck units (G_N = 1)."""
    rp2 = np.asarray(r_plus, dtype=np.float64) ** 2
    l2 = ell ** 2
    return np.pi * (rp2 + 2.0 * l2 * np.log((rp2 - l2) / l2) - (l2 ** 2) / (rp2 - l2))


def compute_all_track31():
    """Compute exact Sen 1-loop, zero-parameter covariant BH remnant, and Cardy microstate tables."""
    # Physical 4D matter spectra
    spectra_specs = [
        ("Pure 4D GR",           0.0,  0.0,  0.0, "Sen 1-loop"),
        ("SM IR (+photon)",      0.0,  0.0,  1.0, "Sen 1-loop"),
        ("SM + Dark U(1)_D (IR)", 0.0, 0.0,  2.0, "Sen 1-loop"),
        ("UV SM + Dark U(1)_D",  4.0, 22.5, 13.0, "Sen 1-loop"),
    ]

    lqg_specs = [
        ("LQG (fixed gamma)",    -0.5, Fraction(-1, 2)),
        ("LQG (Kaul-Majumdar)",  -1.5, Fraction(-3, 2)),
    ]

    remnant_rows = []
    for name, nS, nF, nV, kind in spectra_specs:
        c_sen, c_mic, c_sen_f, c_mic_f = sen_c_log_exact(nS, nF, nV)
        assert c_sen > 0.0, f"Expected c_log^Sen > 0 for {name}"

        # Zero-parameter matching: 2 pi ell^2 / G_N = c_log^Sen (G_N = 1)
        ell_sen = float(np.sqrt(c_sen / (2.0 * np.pi)))
        r_crit = float(np.sqrt(3.0) * ell_sen)
        M_crit = float((3.0 * np.sqrt(3.0) / 4.0) * ell_sen)
        T_max = float(1.0 / (18.0 * np.pi * ell_sen))
        K0 = float(24.0 / (ell_sen ** 4))

        # Exact First-Law covariant remnant entropy at r_crit = sqrt(3) ell
        S_rem = float(covariant_entropy_from_rplus(r_crit, ell_sen))
        S_rem_analytic = float(0.5 * c_sen * (2.5 + 2.0 * np.log(2.0)))
        assert abs(S_rem - S_rem_analytic) < 1e-13
        S_bh_rem = float(np.pi * (r_crit ** 2))  # A_crit / (4 G_N) = 3 pi ell^2 = (3/2) c_log
        dim_H_rem = float(np.exp(S_rem))

        # Also record microcanonical-matched ell if c_mic > 0
        if c_mic > 0.0:
            ell_mic = float(np.sqrt(c_mic / (2.0 * np.pi)))
            M_crit_mic = float((3.0 * np.sqrt(3.0) / 4.0) * ell_mic)
            S_rem_mic = float(0.5 * c_mic * (2.5 + 2.0 * np.log(2.0)))
            dim_H_mic = float(np.exp(S_rem_mic))
        else:
            ell_mic = np.nan
            M_crit_mic = np.nan
            S_rem_mic = np.nan
            dim_H_mic = np.nan

        remnant_rows.append({
            "name": name,
            "nS": nS,
            "nF": nF,
            "nV": nV,
            "c_sen": c_sen,
            "c_sen_frac": str(c_sen_f),
            "c_micro": c_mic,
            "c_micro_frac": str(c_mic_f),
            "ell_sen": ell_sen,
            "r_crit": r_crit,
            "M_crit": M_crit,
            "T_max": T_max,
            "K0": K0,
            "S_bh_rem": S_bh_rem,
            "S_rem": S_rem,
            "dim_H_rem": dim_H_rem,
            "ell_mic": ell_mic,
            "M_crit_mic": M_crit_mic,
            "S_rem_mic": S_rem_mic,
            "dim_H_mic": dim_H_mic,
        })

    # Verify exact Carlip Cardy horizon microstate counting vs Covariant First-Law S_cov
    # across M / M_Pl in [1, 10^4] for all 4 Sen-matched spectra!
    M_grid = np.geomspace(1.0, 1e4, 250)
    M_table = np.array([1.0, 2.0, 5.0, 10.0, 1e2, 1e3, 1e4])
    cardy_profiles = {}

    for row in remnant_rows:
        ell = row["ell_sen"]
        c_log = row["c_sen"]

        def eval_on_masses(M_arr):
            rp = np.array([solve_r_plus_hayward(float(m), ell) for m in M_arr])
            A_plus = 4.0 * np.pi * (rp ** 2)
            S_BH = A_plus / 4.0
            S_cov = covariant_entropy_from_rplus(rp, ell)
            # Carlip Cardy with canonical area normalization A_+ / (4 pi ell^2) = r_+^2 / ell^2:
            # S_Cardy(M) = A_+ / (4 G_N) + c_log^Sen * ln(A_+ / (4 pi ell^2))
            # Note: Carlip Virasoro central charge c_eff = 3 A_+ / (2 pi G_N),
            #       conformal weight Delta_0 = A_+ / (16 pi G_N),
            #       leading Cardy term 2 pi sqrt(c_eff Delta_0 / 6) == A_+ / (4 G_N) identically!
            c_eff = 3.0 * A_plus / (2.0 * np.pi)
            Delta_0 = A_plus / (16.0 * np.pi)
            S_cardy_lead = 2.0 * np.pi * np.sqrt(c_eff * Delta_0 / 6.0)
            assert np.max(np.abs(S_cardy_lead - S_BH) / S_BH) < 1e-14

            S_cardy_norm = S_cardy_lead + c_log * np.log(A_plus / (4.0 * np.pi * ell ** 2))
            S_cardy_raw = S_cardy_lead + c_log * np.log(A_plus / (ell ** 2))
            # Exact subleading difference S_cov - S_cardy_norm = O(ell^2 / r_+^2) -> 0
            diff_abs = S_cov - S_cardy_norm
            diff_rel = np.abs(diff_abs) / S_cov
            return {
                "M": M_arr,
                "r_plus": rp,
                "A_plus": A_plus,
                "S_BH": S_BH,
                "S_cov": S_cov,
                "S_cardy_norm": S_cardy_norm,
                "S_cardy_raw": S_cardy_raw,
                "diff_abs": diff_abs,
                "diff_rel": diff_rel,
            }

        cardy_profiles[row["name"]] = {
            "grid": eval_on_masses(M_grid),
            "table": eval_on_masses(M_table),
        }

    return {
        "remnant_rows": remnant_rows,
        "lqg_specs": lqg_specs,
        "cardy_profiles": cardy_profiles,
        "M_table": M_table,
    }


def main():
    res = compute_all_track31()
    print("=" * 116)
    print("TRACK 31: MICROSCOPIC 4D BLACK-HOLE LOGARITHMIC ENTROPY (SEN 1-LOOP + CARLIP CARDY) & ZERO-PARAMETER REMNANTS")
    print("=" * 116)
    print("[1] Exact Sen (2012) 1-Loop Logarithmic Entropy Coefficients vs. Loop Quantum Gravity:")
    print("-" * 116)
    print(f"  {'Model / Spectrum':24s} | {'(n_S, n_F, n_V)':16s} | {'c_log^Sen':>16s} | "
          f"{'c_log^micro':>16s} | Sign vs Herglotz (c_log > 0)")
    print("-" * 116)
    for r in res["remnant_rows"]:
        spec_str = f"({r['nS']:.0f}, {r['nF']:.1f}, {r['nV']:.0f})"
        cs_str = f"{r['c_sen_frac']:>7s} = {r['c_sen']:+.4f}"
        cm_str = f"{r['c_micro_frac']:>7s} = {r['c_micro']:+.4f}"
        print(f"  {r['name']:24s} | {spec_str:16s} | {cs_str:>16s} | {cm_str:>16s} | EXACT MATCH (+)")
    for name, val, frac in res["lqg_specs"]:
        cs_str = f"{str(frac):>7s} = {val:+.4f}"
        print(f"  {name:24s} | {'N/A (pure LQG)':16s} | {cs_str:>16s} | {'(same)':>16s} | OPPOSITE SIGN (-)")
    print("-" * 116)

    print("\n[2] Zero-Parameter Covariant Regular BH Matching (c_log^cov = 2 pi ell^2 / G_N = c_log^Sen):")
    print("-" * 116)
    print(f"  {'Model / Spectrum':24s} | {'ell_Sen/l_Pl':>12s} | {'r_crit/l_Pl':>11s} | "
          f"{'M_crit/M_Pl':>11s} | {'T_max/M_Pl':>10s} | {'S_BH,rem':>8s} | {'S_rem^Sen':>9s} | {'dim H_rem':>10s}")
    print("-" * 116)
    for r in res["remnant_rows"]:
        print(f"  {r['name']:24s} | {r['ell_sen']:12.5f} | {r['r_crit']:11.5f} | "
              f"{r['M_crit']:11.5f} | {r['T_max']:10.5f} | {r['S_bh_rem']:8.4f} | "
              f"{r['S_rem']:9.4f} | {r['dim_H_rem']:10.2f}")
    print("-" * 116)
    print("  Microcanonical-matched (2 pi ell_micro^2 = c_log^micro, IR spectra with c_log^micro > 0):")
    for r in res["remnant_rows"][:3]:
        print(f"    {r['name']:24s}: ell_mic = {r['ell_mic']:.5f} l_Pl, M_crit = {r['M_crit_mic']:.5f} M_Pl, "
              f"S_rem = {r['S_rem_mic']:.4f} nats, dim H_rem = {r['dim_H_mic']:.2f}")

    print("\n[3] Carlip Cardy Horizon Microstate Counting vs. Covariant First-Law Entropy (M / M_Pl in [1, 10^4]):")
    for model_name in ["Pure 4D GR", "SM + Dark U(1)_D (IR)"]:
        tb = res["cardy_profiles"][model_name]["table"]
        print("-" * 116)
        print(f"  Model: {model_name}")
        print(f"  {'M/M_Pl':>9s} | {'r_+/l_Pl':>11s} | {'A_+/(4G_N)':>14s} | {'S_cov(M)':>14s} | "
              f"{'S_Cardy(M)':>14s} | {'S_cov - S_Cardy':>15s} | {'Rel. Diff':>11s}")
        print("-" * 116)
        for i in range(len(tb["M"])):
            print(f"  {tb['M'][i]:9.1f} | {tb['r_plus'][i]:11.4f} | {tb['S_BH'][i]:14.4f} | "
                  f"{tb['S_cov'][i]:14.4f} | {tb['S_cardy_norm'][i]:14.4f} | "
                  f"{tb['diff_abs'][i]:+15.6e} | {tb['diff_rel'][i]:11.3e}")
    print("=" * 116)


if __name__ == "__main__":
    main()
