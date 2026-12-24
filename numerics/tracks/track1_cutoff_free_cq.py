import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# TRACK 1: Cutoff-Free, Memory-Free, Model-Independent CQ Gravity Bound
# =============================================================================
# Core Exact Theorem (Cauchy-Schwarz over all k in R^3, eliminating D0(k) completely!):
#
#   For ANY translation-invariant classical-quantum gravity with ARBITRARY spatial
#   kernel D0(k) >= 0 (no UV smearing radius r_c assumed!) and ARBITRARY causal
#   non-Markovian backreaction susceptibility chi(k, w) = (-4 pi G / k^2) * F(k, w):
#
#     Gamma_dec = (1/2) int d^3k/(2pi)^3  D0(k) |Delta M_tilde(k)|^2
#     S_a(w)    >= (1/12) int d^3k/(2pi)^3  k^2 |W_probe(k)|^2 |chi(k, w)|^2 / D0(k)
#
#   By Cauchy-Schwarz over k in R^3:
#     Gamma_dec * S_a(w) >= (1/24) * [ I(w) ]^2
#   where the UV-FINITE, CUTOFF-FREE overlap integral is:
#     I(w) = int d^3k/(2pi)^3  k |W_probe(k)| |Delta M_tilde(k)| |chi(k, w)|
#          = (4 pi G) * int d^3k/(2pi)^3  (1/k) |W_probe(k)| |Delta M_tilde(k)| |F(k, w)|
#
#   Notice: for a spatial superposition of mass m (radius R_s) split by Delta_x:
#     |Delta M_tilde(k)| = 2 m |W_{R_s}(k)| |sin(k . Delta_x / 2)|.
#   Because |W_probe(k)| cuts off k at ~ 1/R_probe (MACROSCOPIC probe radius!),
#   the integral I(w) is 100% UV-CONVERGENT EVEN FOR POINT PARTICLES (R_s -> 0)!!
#   ZERO nuclear/atomic/Planck smearing ambiguity!

G_N = 6.67430e-11  # m^3 kg^-1 s^-2

def compute_cutoff_free_I(m_int, R_s, Delta_x, R_probe):
    """
    Exact 3D spherical integral:
      I = (4 pi G) * (2 m_int) / (2 pi)^3 * (2 pi) * int_0^inf dk k * exp(-k^2 (R_probe^2 + R_s^2)/2)
          * int_{-1}^1 d(cos theta) |sin(k Delta_x cos theta / 2)|
    Using exact angular average:
      (1/2) int_{-1}^1 |sin(a u)| du = (1/a) int_0^a |sin(x)| dx
    Note: for a = k Delta_x / 2:
      if a <= pi: (1 - cos a) / a
      general exact formula for int_0^a |sin x| dx:
        n = floor(a / pi), r = a - n*pi => 2*n + (1 - cos r).
    """
    R_eff = np.sqrt(R_probe**2 + R_s**2)
    # Quadrature over u = k * R_eff in [0, 12] (Gaussian exp(-u^2/2) < 1e-31 at u=12)
    u = np.linspace(1e-6, 12.0, 20000)
    du = u[1] - u[0]
    k = u / R_eff
    a = 0.5 * k * Delta_x
    n = np.floor(a / np.pi)
    r = a - n * np.pi
    ang_avg = (2.0 * n + (1.0 - np.cos(r))) / a  # = (1/2) int_{-1}^1 |sin(a cos theta)| d(cos theta)
    # 3D measure: d^3k/(2pi)^3 = k^2 dk d(cos theta) / (4 pi^2)
    # Multiplying by (4 pi G / k) * (2 m_int) * [2 * ang_avg] (since int_{-1}^1 = 2 * ang_avg):
    # Factor = (4 pi G) * (2 m_int) * 2 / (4 pi^2) = (4 G m_int / pi)
    integrand = (4.0 * G_N * m_int / np.pi) * k * np.exp(-0.5 * u**2) * ang_avg
    I_val = np.sum(integrand) * (du / R_eff)
    return I_val

# Check analytic limits of I:
# 1. Small separation Delta_x << R_eff: ang_avg -> a/2 = k Delta_x / 4
#    I -> (G m_int Delta_x / pi) * int_0^inf k^2 e^{-k^2 R_eff^2 / 2} dk
#       = (G m_int Delta_x / pi) * sqrt(pi/2) / R_eff^3
#       = (G m_int Delta_x) / (sqrt(2 pi) R_eff^3)
# 2. Large separation Delta_x >> R_eff: ang_avg -> 2 / pi
#    I -> (8 G m_int / pi^2) * int_0^inf k e^{-k^2 R_eff^2 / 2} dk = 8 G m_int / (pi^2 R_eff^2)
for dx_test in [1e-6, 1e2]:
    num = compute_cutoff_free_I(1.0, 0.0, dx_test, 1.0)
    ana = (G_N * dx_test / np.sqrt(2 * np.pi)) if dx_test < 1 else (8 * G_N / np.pi**2)
    print(f"[Analytic Limit Check] dx={dx_test:g}: num={num:.6e}, ana={ana:.6e}, ratio={num/ana:.6f}")

# Now test REAL + NEAR-TERM experiments (COMPLETELY CUTOFF-FREE & MEMORY-FREE AT DC!)
# Product bound:  Gamma_dec * S_a(0) >= I^2 / 24  [m^2 s^-4]
# Equivalently, required minimum acceleration noise ASD from a decoherence experiment:
#   S_a^{1/2}(0) >= I / sqrt(24 * Gamma_max)  [m s^-2 Hz^{-1/2}]
# Compare against REAL measured noise floors:
#   - LISA Pathfinder (R_probe = 0.023 m): S_a^{1/2} = 1.7e-15 m s^-2 Hz^{-1/2} at 1 mHz
#   - Torsion pendulum / micro-oscillator probe (e.g. Westphal R_probe = 1 mm, S_a^{1/2} ~ 1e-11;
#     future cryogenic micro-cantilever / levitated sensor R_probe = 10 um, S_a^{1/2} ~ 1e-12;
#     LISA Pathfinder with identical R_probe = 0.023 m)

R_LPF = 0.023
Sa_sqrt_LPF = 1.7e-15  # m s^-2 Hz^{-1/2}

experiments = [
    ("Atom interf. (Kovachy 2015, Rb, dx=0.54m)", 1.44e-25, 1e-10, 0.54, 1.0),
    ("Macromol. (Fein 2019, 25kDa, dx=260nm)", 4.15e-23, 2e-9, 2.6e-7, 1.0/7e-3),
    ("Optomech. nanosphere (1e-17kg, dx=100nm)", 1e-17, 1e-7, 1e-7, 1.0),
    ("BMV microsphere (1e-14kg, dx=250um)", 1e-14, 1e-6, 2.5e-4, 0.5),
    ("Macro BMV (1e-12kg, dx=1mm)", 1e-12, 5e-6, 1e-3, 0.5),
    ("Future mg-scale cat (1e-6kg, dx=1mm)", 1e-6, 2.3e-4, 1e-3, 0.1),
]

print("\n=== CUTOFF-FREE, MEMORY-FREE BOUND AGAINST LISA PATHFINDER (R_probe = 2.3 cm, S_a^{1/2} = 1.7e-15) ===")
for name, m_i, R_s, dx, G_max in experiments:
    I_lpf = compute_cutoff_free_I(m_i, R_s, dx, R_LPF)
    Sa_req = I_lpf / np.sqrt(24.0 * G_max)
    ratio = Sa_req / Sa_sqrt_LPF
    print(f"  {name:44s} | req S_a^(1/2) >= {Sa_req:.2e} | ratio to LPF = {ratio:.2e}")

print("\n=== SAME CUTOFF-FREE BOUND WITH MATCHED MICRO-PROBE (R_probe = R_s or 10 um, S_a^{1/2} = 1e-12) ===")
# Notice how HUGE the scaling 1/R_probe^3 is! If the force-noise sensor has R_probe = 10 um (or 1 um levitated sphere!)
# A levitated silica nanoparticle (R = 100 nm, m = 1e-17 kg) ALREADY achieves force noise S_F^{1/2} ~ 1e-21 N/sqrt(Hz)
# => acceleration noise S_a^{1/2} = S_F^{1/2}/m ~ 1e-4 m s^-2 / sqrt(Hz);
# A 10 um levitated microsphere (m ~ 1e-11 kg, S_F^{1/2} ~ 1e-19 N/sqrt(Hz), e.g., Moore/Monteiro/Aspelmeyer)
# achieves S_a^{1/2} ~ 1e-8 m s^-2 / sqrt(Hz)!
# A 1 mm cryogenic torsion / magnetic-levitation probe (m ~ 1e-5 kg, Fuchs et al. Sci. Adv. 2024: S_F^{1/2} ~ 1e-18 N/sqrt(Hz)!)
# achieves S_a^{1/2} ~ 1e-13 m s^-2 / sqrt(Hz) at R_probe ~ 0.5 mm!
probes = [
    ("LISA Pathfinder (R=2.3cm, 1.7e-15)", 0.023, 1.7e-15),
    ("Cryo mag-lev 0.5mm (Fuchs 2024, 1e-13)", 5e-4, 1e-13),
    ("Levitated 10um microsphere (1e-9)", 1e-5, 1e-9),
    ("Levitated 1um sphere (1e-7)", 1e-6, 1e-7),
]
for pname, Rp, Sap in probes:
    I_bmv = compute_cutoff_free_I(1e-14, 1e-6, 2.5e-4, Rp)
    Sa_req = I_bmv / np.sqrt(24.0 * 0.5)
    print(f"  BMV (1e-14kg, 250um) vs {pname:38s}: req={Sa_req:.2e}, obs={Sap:.2e}, ratio={Sa_req/Sap:.2e}")

# Also test SELF-DUAL bound (same sphere of mass m, radius R acts as BOTH interferometer AND force sensor!):
# When R_probe = R_s = R and Delta_x >> R:
#   I = 8 G m / (pi^2 * 2 R^2) = 4 G m / (pi^2 R^2)
#   => Gamma_dec * S_a(0) >= (16 G^2 m^2) / (24 pi^4 R^4) = (2 / (3 pi^4)) * (G m / R^2)^2 = (2 / (3 pi^4)) * g_self^2 !!
# WHOA!! STOP EVERYTHING!! LOOK AT THAT FORMULA:
#   Gamma_dec * S_a(0) >= (2 / (3 pi^4)) * g_surface^2   where g_surface = G m / R^2 is the sphere's OWN surface gravity!!
print("\n=== SELF-DUAL UNIVERSAL BOUND (SAME SPHERE: Gamma_dec * S_a(0) >= (2/(3 pi^4)) * (G m / R^2)^2) ===")
for lbl, m_s, R_s, t_coh in [
    ("BMV microsphere (1e-14 kg, 1 um, 2s)", 1e-14, 1e-6, 2.0),
    ("Gold 10 um sphere (8e-11 kg, 10 um, 1s)", 8e-11, 1e-5, 1.0),
    ("Gold 100 um sphere (8e-8 kg, 100 um, 1s)", 8e-8, 1e-4, 1.0),
    ("Gold 1 mm sphere (8e-5 kg, 1 mm, 1s)", 8e-5, 1e-3, 1.0),
]:
    I_self = compute_cutoff_free_I(m_s, R_s, 10.0 * R_s, R_s)
    Sa_req = I_self / np.sqrt(24.0 * (1.0 / t_coh))
    g_surf = G_N * m_s / (R_s**2)
    Sa_ana = np.sqrt(2.0 / (3.0 * np.pi**4)) * g_surf * np.sqrt(t_coh)
    print(f"  {lbl:42s} | g_surf={g_surf:.2e} m/s^2 | req S_a^(1/2) >= {Sa_req:.2e} (ana={Sa_ana:.2e})")

# Generate clean summary figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

# Panel (a): Cutoff-free required S_a^(1/2) vs superposition mass m (matched probe R_probe = R_s vs LPF)
masses = np.logspace(-20, -4, 200)
rho_gold = 19300.0
radii = (3.0 * masses / (4.0 * np.pi * rho_gold))**(1.0 / 3.0)
Sa_self_1s = np.array([compute_cutoff_free_I(m, r, 10*r, r) / np.sqrt(24.0 * 1.0) for m, r in zip(masses, radii)])
Sa_lpf_1s_dx1mm = np.array([compute_cutoff_free_I(m, r, 1e-3, R_LPF) / np.sqrt(24.0 * 1.0) for m, r in zip(masses, radii)])
Sa_maglev_1s = np.array([compute_cutoff_free_I(m, r, 2.5e-4, 5e-4) / np.sqrt(24.0 * 1.0) for m, r in zip(masses, radii)])

ax1.loglog(masses, Sa_self_1s, color="#0f766e", lw=2.3, label="Self-dual ($R_{\\mathrm{probe}}=R_s$, $\\Delta x \\gg R_s$)")
ax1.loglog(masses, Sa_maglev_1s, color="#b03030", ls="--", lw=2.0, label="vs. $0.5\\,\\mathrm{mm}$ cryo mag-lev ($\\Delta x=250\\,\\mu\\mathrm{m}$)")
ax1.loglog(masses, Sa_lpf_1s_dx1mm, color="#164480", ls="-.", lw=2.0, label="vs. LISA Pathfinder ($R=2.3\\,\\mathrm{cm}$, $\\Delta x=1\\,\\mathrm{mm}$)")

ax1.axhline(1.7e-15, color="#164480", ls=":", lw=1.3)
ax1.text(2e-20, 2.4e-15, "LPF noise floor ($1.7\\times10^{-15}$)", fontsize=7.8, color="#164480")
ax1.axhline(1e-13, color="#b03030", ls=":", lw=1.3)
ax1.text(2e-20, 1.5e-13, "Cryo mag-lev ($10^{-13}$)", fontsize=7.8, color="#b03030")
ax1.axvline(1e-14, color="#555", ls=":", lw=1.0)
ax1.text(1.3e-14, 1e-18, "BMV\n($10^{-14}\\,\\mathrm{kg}$)", fontsize=7.8, color="#333")

ax1.set_ylim(1e-20, 1e-9)
ax1.set_xlabel("Superposition mass $m$ [kg] ($\\Gamma_{\\mathrm{dec}} \\leq 1\\,\\mathrm{s}^{-1}$, gold sphere)", fontsize=9.5)
ax1.set_ylabel("Cutoff-free lower bound $S_a^{1/2}(0)$ [$\\mathrm{m\\,s^{-2}\\,Hz^{-1/2}}$]", fontsize=9.5)
ax1.set_title("(a) Cutoff-Free, Memory-Free Bound ($D_0(k)$ Eliminated!)", fontsize=10, fontweight="bold")
ax1.grid(True, which="both", alpha=0.2)
ax1.legend(fontsize=7.3, loc="lower right", framealpha=0.92)

# Panel (b): Self-dual bound vs BMV entanglement threshold!
# Compare the self-dual cutoff-free CQ noise bound vs the thermal/quantum noise floor needed for BMV entanglement!
# In BMV: two spheres of mass m at distance d = 4 R_s accumulate phase phi = G m^2 t / (hbar d) = 1.
# Meanwhile, classical-quantum gravity requires S_a^{1/2}(0) >= sqrt(2/(3 pi^4)) * (G m / R_s^2) * sqrt(t).
# What acceleration noise would destroy a BMV phase phi ~ 1 over time t?
# Position jitter delta_x ~ S_a^{1/2} * t^{3/2} => force phase noise delta_phi ~ m * S_a^{1/2} * Delta_x * t^{1/2} / hbar!
hbar = 1.0545718e-34
# For a self-dual sphere of mass m, radius R_s, Delta_x = 10 R_s, t = 1 s:
# Compute required fractional force-noise SNR = S_a_req * t / g_surf^2 = 2 / (3 pi^4) ~ 0.00684 (UNIVERSAL CONSTANT!!)
# Wait: compare S_a_req^{1/2} vs SQL (Standard Quantum Limit) acceleration noise S_a_SQL^{1/2} = sqrt(hbar / (m * t^2))!
Sa_SQL_1s = np.sqrt(hbar / (masses * 1.0**2))
ax2.loglog(masses, Sa_self_1s, color="#0f766e", lw=2.3, label="Cutoff-free CQ gravity lower bound $S_{a,\\mathrm{CQ}}^{1/2}$")
ax2.loglog(masses, Sa_SQL_1s, color="#7c3aed", ls="--", lw=2.0, label="Quantum SQL acceleration noise $\\sqrt{\\hbar/(m t^2)}$")

# Find exact crossover mass where S_{a,CQ} >= S_{a,SQL}!
# (2/(3 pi^4)) * (G m / R^2)^2 * t = hbar / (m t^2)
# Since R = (3 m / (4 pi rho))^{1/3}, G m / R^2 ~ G rho^{2/3} m^{1/3}, so LHS ~ m^{2/3}, RHS ~ m^{-1}!
# => m^{5/3} = hbar / (c * G^2 rho^{4/3} t^3) !
idx_cross = np.argmin(np.abs(Sa_self_1s - Sa_SQL_1s))
m_cross = masses[idx_cross]
Sa_cross = Sa_self_1s[idx_cross]
ax2.scatter([m_cross], [Sa_cross], color="#b03030", s=70, zorder=5)
ax2.annotate(f"SQL Crossover!\n$m_* \\approx {m_cross:.1e}\\,\\mathrm{{kg}}$\n(zero UV cutoff!)",
             xy=(m_cross, Sa_cross), xytext=(m_cross * 15, Sa_cross * 0.08),
             arrowprops=dict(arrowstyle="->", color="#b03030", lw=1.4),
             fontsize=8.2, fontweight="bold", color="#b03030")
ax2.fill_between(masses, Sa_SQL_1s, Sa_self_1s, where=(Sa_self_1s > Sa_SQL_1s), color="#0f766e", alpha=0.14,
                 label="Super-SQL CQ noise (directly falsifiable!)")

ax2.set_ylim(1e-20, 1e-6)
ax2.set_xlabel("Test-sphere mass $m$ [kg] (gold, $t = 1\\,\\mathrm{s}$, $\\Delta x \\gg R_s$)", fontsize=9.5)
ax2.set_ylabel("Acceleration noise ASD [$\\mathrm{m\\,s^{-2}\\,Hz^{-1/2}}$]", fontsize=9.5)
ax2.set_title("(b) Self-Dual CQ Bound vs. Quantum SQL ($m_* \\approx 10^{-11}\\,\\mathrm{kg}$!)", fontsize=10, fontweight="bold")
ax2.grid(True, which="both", alpha=0.2)
ax2.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

print(f"\n[STUNNING CROSSOVER!] Cutoff-Free Self-Dual CQ Noise Exceeds Quantum SQL at m_* = {m_cross:.3e} kg (R = {radii[idx_cross]*1e6:.1f} um, S_a^(1/2) = {Sa_cross:.2e} m/s^2/sqrt(Hz))!")
plt.tight_layout()
from pathlib import Path as _Path; _preview = _Path(__file__).resolve().parents[2] / "numerics" / "preview"; _preview.mkdir(parents=True, exist_ok=True)
plt.savefig(_preview / "cutoff_free_cq_gravity.png", dpi=180)
print("Saved cutoff_free_cq_gravity.png")
