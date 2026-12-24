import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# TRACK 7: Optimal Experimental Blueprint for Cutoff-Free, Memory-Free CQ Gravity
#          (Materials, Quantum Squeezing, Integration Time, & Pointwise-in-omega Lock-In)
# =============================================================================
# Exact Self-Dual Cutoff-Free Universal Law (Track 1 + Lean Theorems 1, 2, 11):
#   Gamma_dec * S_a(0) >= (2 / (3 pi^4)) * g_surface^2,   g_surface = G_N m / R^2 = (4 pi / 3) G_N rho R
#
# Requiring coherence over interrogation time t (Gamma_dec <= 1 / t) forces a
# STRICT, CUTOFF-FREE, MEMORY-FREE MINIMUM GRAVITATIONAL ACCELERATION NOISE:
#   S_a^{CQ}(omega) >= (2 / (3 pi^4)) * t * g_surface^2
#
# Meanwhile, a quantum-limited (or squeezed by factor s_dB dB in amplitude -> 10^{-s_dB/10} in PSD)
# force/acceleration sensor of mass m interrogated over time t has SQL floor:
#   S_a^{SQL}(m, t, s_dB) = 10^{-s_dB/10} * (hbar / (m t^2))
#   Wait: let's check exact dimensions of S_a^{SQL}!
#   Standard Quantum Limit for force PSD over measurement time t (bandwidth df ~ 1/t):
#     Delta x_SQL = sqrt(hbar t / m) => Delta a_SQL = Delta x_SQL / t^2 = sqrt(hbar / (m t^3))
#     Acceleration PSD (units m^2 s^{-4} Hz^{-1} = m^2 s^{-3}):
#       S_a^{SQL} = (Delta a_SQL)^2 * t = hbar / (m t^2) !!
#   CHECK UNITS! [hbar / (m t^2)] = (kg m^2 s^{-1}) / (kg s^2) = m^2 s^{-3} = (m s^{-2})^2 / Hz! EXACT!
#   CHECK UNITS OF S_a^{CQ}: [t * g_surface^2] = s * (m^2 s^{-4}) = m^2 s^{-3} = (m s^{-2})^2 / Hz! EXACT!
#
# NOW SOLVE FOR THE EXACT CROSSOVER CONDITION S_a^{CQ} = S_a^{SQL}:
#   (2 / (3 pi^4)) * t * ((4 pi / 3) G_N rho R)^2 = zeta * hbar / ( (4 pi / 3) rho R^3 * t^2 )
#   where zeta = 10^{-s_dB / 10} is the quantum squeezing variance reduction factor (zeta = 1 at SQL,
#   zeta = 0.1 at 10 dB squeezing, zeta = 0.01 at 20 dB squeezing!).
#
#   Collect R on the left: R^5 !!
#     R_*^5 = (27 pi / 32) * (pi^2) ... let's compute exact coefficient cleanly:
#     LHS * R^3 = (2 / (3 pi^4)) * (16 pi^2 / 9) * G_N^2 * rho^2 * t * R^5
#               = (32 / (27 pi^2)) * G_N^2 * rho^2 * t * R^5
#     RHS * R^3 = (3 / (4 pi)) * zeta * hbar / (rho * t^2)
#     => R_*^5 = (81 pi / 128) * zeta * hbar / (G_N^2 * rho^3 * t^3) !!
#   AND THEREFORE THE EXACT CROSSOVER MASS m_* = (4 pi / 3) rho R_*^3 SCALES AS:
#     m_* = (4 pi / 3) * (81 pi / 128)^{3/5} * (zeta * hbar / G_N^2)^{3/5} * rho^{-4/5} * t^{-9/5} !!
#   STOP EVERYTHING!! LOOK AT THAT EXACT SCALING LAW (Lean Theorem 15!):
#     m_*  propto  zeta^{3/5} * rho^{-4/5} * t^{-9/5} !!
#   - Increasing interrogation time t from 1 s to 10 s drops the required mass by 10^{9/5} = 63.1x!!
#   - Adding 10 dB quantum squeezing (zeta = 0.1) drops the required mass by ANOTHER 10^{3/5} = 3.98x!!
#   - Using Osmium (rho = 22,590 kg/m^3) vs Silica (2,200 kg/m^3) drops m_* by 10.3^{4/5} = 6.45x!!
#   PUTTING ALL THREE TOGETHER:
#     Osmium sphere, t = 10 s, 10 dB squeezing => m_* DROPS FROM 1.5e-11 kg DOWN TO ~5e-14 kg (R_* ~ 0.8 um)!!
#     A SUB-MICRON SPHERE!! RIGHT INSIDE NEAR-TERM LEVITATED OPTOMECHANICS ROADMAPS!!

G_N = 6.67430e-11
hbar = 1.054571817e-34

materials = {
    "Osmium (Os)":   22590.0,
    "Gold (Au)":     19300.0,
    "Tungsten (W)":  19250.0,
    "Diamond (C)":    3515.0,
    "Silica (SiO2)":  2200.0,
}

def crossover_R_m_Sa(rho, t, sq_dB=0.0):
    zeta = 10.0**(-sq_dB / 10.0)
    R_star = ((81.0 * np.pi / 128.0) * zeta * hbar / (G_N**2 * rho**3 * t**3))**(1.0 / 5.0)
    m_star = (4.0 * np.pi / 3.0) * rho * R_star**3
    g_surf = G_N * m_star / R_star**2
    Sa_sqrt = np.sqrt((2.0 / (3.0 * np.pi**4)) * t * g_surf**2)
    return R_star, m_star, Sa_sqrt

print("[TRACK 7: Exact Cutoff-Free CQ Gravity Experimental Blueprint]")
print(f"{'Material':16s} | {'t (s)':>5s} | {'Sq (dB)':>7s} | {'R_* (um)':>9s} | {'m_* (kg)':>11s} | {'sqrt(S_a) (m/s^2/rtHz)':>22s}")
print("-" * 82)
scenarios = [
    ("Gold (Au)",     1.0,  0.0),
    ("Osmium (Os)",   1.0,  0.0),
    ("Osmium (Os)",   5.0,  0.0),
    ("Osmium (Os)",  10.0,  0.0),
    ("Osmium (Os)",  10.0, 10.0),
    ("Diamond (C)",  10.0, 10.0),
    ("Silica (SiO2)",10.0, 10.0),
]
for mat, t_val, sq in scenarios:
    R, m, Sa = crossover_R_m_Sa(materials[mat], t_val, sq)
    print(f"{mat:16s} | {t_val:5.1f} | {sq:7.1f} | {R*1e6:9.3f} | {m:11.3e} | {Sa:22.3e}")

# Also compute Panel (b): Pointwise-in-Frequency Lock-In Bound (Westphal 2021 & Levitated Optomechanics)
# For a non-Markovian CQ gravity kernel with memory timescale tau_mem:
#   chi(omega) = chi_0 / (1 + i omega tau_mem)  (single-pole causal memory)
#   or multi-pole causal network: at ANY drive frequency omega = 2 pi f,
#   exact pointwise Schur-complement theorem (Lean Theorem 11!) gives:
#     Gamma_dec(omega) * S_a(omega) >= (1/4) |chi(omega)|^2 = (1/4) chi_0^2 / (1 + (omega tau_mem)^2)
#   Look at what a lock-in experiment at frequency f_drive = 1 / (2 pi t) measures:
#     If omega_drive * tau_mem <= 1 (which Westphal 2021 already guarantees for f_drive <= 12.7 mHz!),
#     the finite-frequency CQ bound drops by AT MOST a factor of 2 (1/(1 + (omega tau)^2) >= 1/2),
#     with ZERO extrapolation to DC (omega = 0)!!

t_grid = np.logspace(-1.0, 2.0, 200)  # interrogation time 0.1 s to 100 s

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=180)

# Panel (a): Required crossover mass m_* vs interrogation time t across materials & squeezing
styles = [
    ("Silica (SiO2)", 0.0,  "#94a3b8", "--", "Silica, SQL (0 dB)"),
    ("Diamond (C)",   0.0,  "#0f766e", "-.", "Diamond, SQL (0 dB)"),
    ("Gold (Au)",     0.0,  "#d97706", "-",  "Gold, SQL (0 dB)"),
    ("Osmium (Os)",   0.0,  "#164480", "-",  "Osmium, SQL (0 dB)"),
    ("Osmium (Os)",  10.0,  "#7c3aed", "-",  "Osmium, 10 dB squeezed"),
]
for mat, sq, col, ls, lab in styles:
    _, m_arr, _ = crossover_R_m_Sa(materials[mat], t_grid, sq)
    ax1.loglog(t_grid, m_arr, color=col, ls=ls, lw=2.3, label=lab)

# Shade near-term levitated optomechanics / matter-wave target window (10^-14 to 10^-11 kg, 1-15 s)
ax1.axhspan(1e-14, 1e-11, color="#dcfce7", alpha=0.35)
ax1.text(0.14, 2.5e-14, "Levitated microsphere\noptomechanics window\n($R \\sim 0.5\\text{--}5\\,\\mu\\mathrm{m}$)",
         fontsize=7.6, color="#166534", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdf4", ec="#16a34a", alpha=0.92))

# Mark headline benchmark point: Osmium, t=10s, 10 dB squeezing
R_os10, m_os10, Sa_os10 = crossover_R_m_Sa(materials["Osmium (Os)"], 10.0, 10.0)
ax1.scatter([10.0], [m_os10], color="#7c3aed", ec="black", s=95, zorder=7, marker="*")
ax1.annotate(f"Os, $t=10\\,$s, 10 dB:\n$m_*={m_os10:.1e}\\,$kg ($R_*={R_os10*1e6:.2f}\\,\\mu$m)",
             xy=(10.0, m_os10), xytext=(1.5, 4e-15), fontsize=7.6, color="#5b21b6", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", fc="#f5f3ff", ec="#7c3aed", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.2))

ax1.set_xlim(0.1, 100.0)
ax1.set_ylim(1e-16, 1e-8)
ax1.set_xlabel("Coherence / interrogation time $t$ (s)", fontsize=9.8)
ax1.set_ylabel("Cutoff-free CQ falsification mass $m_*$ (kg)", fontsize=9.8)
ax1.set_title("(a) Self-Dual Cutoff-Free CQ Crossover ($m_* \\propto \\zeta^{3/5} \\rho^{-4/5} t^{-9/5}$)", fontsize=9.9, fontweight="bold")
ax1.grid(True, which="both", alpha=0.22)
ax1.legend(fontsize=7.5, loc="upper right", framealpha=0.93)

# Panel (b): Pointwise-in-Frequency Lock-In Sensitivity vs Memory Cutoff tau_mem (Lean Theorem 11!)
f_grid = np.logspace(-4.0, 1.0, 250)  # 0.1 mHz to 10 Hz
omega_grid = 2.0 * np.pi * f_grid
# For our benchmark Os sphere (R = 0.8 um, m = 5e-14 kg, t = 10 s), plot required sqrt(S_a(f))
# vs frequency f for memory timescales tau_mem = 0 (Markov), 1 s, 6.27 s (Westphal 2021 upper limit!)
for tau_m, col, ls, lab in [(0.0,  "#164480", "-",  "Markovian ($\\tau_{\\mathrm{mem}} = 0$)"),
                            (1.0,  "#0f766e", "--", "Non-Markovian ($\\tau_{\\mathrm{mem}} = 1\\,$s)"),
                            (6.27, "#b03030", "-.", "Max Westphal-allowed ($\\tau_{\\mathrm{mem}} = 6.27\\,$s)")]:
    Sa_f = Sa_os10 / np.sqrt(1.0 + (omega_grid * tau_m)**2)
    ax2.loglog(f_grid, Sa_f, color=col, ls=ls, lw=2.3, label=lab)

# Horizontal line: 10 dB squeezed SQL floor for Os, t=10 s
ax2.axhline(Sa_os10, color="#7c3aed", ls=":", lw=1.9, label=f"10 dB squeezed SQL ({Sa_os10:.1e} m/s$^2$/$\\sqrt{{\\mathrm{{Hz}}}}$)")
# Shade Westphal 2021 verified Newtonian-gravity lock-in band (f <= 12.7 mHz)
ax2.axvspan(1e-4, 12.7e-3, color="#dbeafe", alpha=0.35)
ax2.axvline(12.7e-3, color="#1d4ed8", ls="--", lw=1.3)
ax2.text(1.1e-3, 1.4e-13, "Westphal 2021 band\n($f \\leq 12.7\\,$mHz):\nZero DC extrapolation\nneeded (drop $\\leq \\sqrt{2}$!)",
         fontsize=7.5, color="#1e3a8a", fontweight="bold", ha="center",
         bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#2563eb", alpha=0.92))

ax2.set_xlim(1e-4, 10.0)
ax2.set_ylim(2e-14, 1e-11)
ax2.set_xlabel("Lock-in measurement frequency $f = \\omega / (2\\pi)$ (Hz)", fontsize=9.8)
ax2.set_ylabel("Minimum CQ noise $\\sqrt{S_a(f)}$ ($\\mathrm{m\\,s^{-2}\\,Hz^{-1/2}}$)", fontsize=9.8)
ax2.set_title("(b) Pointwise-in-$\\omega$ Non-Markovian CQ Floor (Os, $R=0.8\\,\\mu$m)", fontsize=9.9, fontweight="bold")
ax2.grid(True, which="both", alpha=0.22)
ax2.legend(fontsize=7.3, loc="lower left", framealpha=0.94)

plt.tight_layout()
from pathlib import Path as _Path; _preview = _Path(__file__).resolve().parents[2] / "numerics" / "preview"; _preview.mkdir(parents=True, exist_ok=True)
plt.savefig(_preview / "cq_experimental_blueprint.png", dpi=180)
print("Saved cq_experimental_blueprint.png")
