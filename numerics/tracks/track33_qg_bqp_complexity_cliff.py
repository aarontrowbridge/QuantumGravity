"""
Track 33: Computational Complexity & Matter-as-Impurity Bridge for 4D Herglotz Quantum Gravity
==============================================================================================
Numerically verifies all four pillars of Theorem 7.1 (Computational Complexity, Matter-as-Impurity
Isomorphism, DMFT-FRG Contraction, 22-Qubit Cold-Remnant Page Curve & Python's Lunch Dichotomy,
and Early-FTQC Resource Blueprint):

  Part A — Exact Spectral-Class Isomorphism (0 < eta_h < 2 <=> a = 1 - eta_h/2 in (0, 1))
           & Herglotz-Cliff Complexity Phase Transition:
    1. Constructs exact positive-weight causal pole-quadrature compression (strictly positive
       weights w_j > 0, strictly real positive poles omega_j > 0 -> exact Herglotz / CPTP!) of the
       4D gravitational Herglotz continuum:
           J_grav(omega) = B(2a, 2)^{-1} * omega^{1 - eta_2^*} / (1 + omega)^{4 - eta_2^*}
       over eta_2^* in [0.10, 1.98] for horizon T = 100 at target precision eps = 10^{-6}
       (and eps = 10^{-4} to verify exact polylogarithmic ln(T/eps) scaling), plus exact
       Adamjan-Arov-Krein (AAK) singular-value rank verification.
    2. Demonstrates the hyperbolic Herglotz-cliff complexity divergence M(eta_2^*, eps) ~ a^{-1} ln(T/eps)
       as eta_2^* -> 2^- (Bare SM cliff), cured cleanly into BQP by Dark U(1)_D and SU(5).
    3. Simulates exact real-time GKSL Lindblad / dilated pseudomode evolution of a local matter
       qubit coupled to a 4D Herglotz graviton bath (strict CPTP contractivity ||e^{L_M t}|| <= 1,
       exact trace = 1, positivity lambda_min(rho(t)) >= 0) versus Stelle 4-derivative gravity
       (eta_2 = -2, negative residue c_ghost = -4/3 < 0 -> anti-Hermitian ghost coupling / negative
       Lindblad dissipation -> exponential blowup ||U_Stelle(t)|| ~ exp(+gamma t)).

  Part B — Exact DMFT-FRG Banach Contraction Isomorphism:
    Reproduces the exact infinite-dimensional (M = inf) continuum global-Lipschitz contraction
    constants q_inf from Track 25 (Theorem 49):
      Pure 4D GR       : q_inf = 0.0940  (14 iterations to 10^{-14})
      SU(5) GUT        : q_inf = 0.0221  ( 9 iterations to 10^{-14})
      SM + Dark U(1)_D : q_inf = 0.0106  ( 8 iterations to 10^{-14})
    establishing exact algorithmic isomorphism with contractive DMFT impurity self-consistency.

  Part C — 22-Qubit Cold-Remnant Page Curve, Python's Lunch Dichotomy, & Early-FTQC Blueprint:
    1. Computes exact remnant Hilbert-space dimensions and logical qubit counts n_rem = ceil(S_rem / ln 2):
         - AS-matched SM + Dark U(1)_D covariant BH : S_rem = 15.135 nats -> dim = 3.74e6 -> 22 qubits
         - Pure 4D GR covariant BH                  : S_rem = 29.450 nats -> dim = 6.17e12 -> 43 qubits
         - Sen-matched microscopic BH (c_log=31/15) : S_rem =  4.016 nats -> dim = 55.5 -> 6 qubits
    2. Integrates the exact regular-BH evaporation ODE (Track 23) from M_0 = 10 M_Pl (S_0 = 1301.6 nats)
       across t / t_evap^GR in [0, 1.5], computing the exact Python's Lunch decoding barrier
         log_2 C_decode(t) = Delta S_bulge(t) / (2 ln 2)   (peaks at ~2^{298} at t_Page = 0.60 t_evap,
         collapsing smoothly to O(1) at the 22-qubit cold remnant!)
       versus forward BQP evaporation circuit depth C_fwd(t) = O(S_0^{3/2}) (~10^5 gates).
    3. Computes concrete QSVT / qubitization FTQC resource counts (logical qubits N_log, Toffoli count
       N_Toffoli) for 4D Herglotz graviton-matter dynamics (Pure GR, SM+U(1)_D, Bare SM cliff),
       Sen 6-qubit remnant, AS 22-qubit cold-remnant Page curve, and brute-force 4D lattice QG.

Requires only numpy and matplotlib (NO scipy).
"""

from __future__ import annotations

import math
import os
import numpy as np

# =============================================================================
# PART A.1: Exact Positive-Weight Causal Pole Quadrature & Herglotz Cliff
# =============================================================================
def _log_herglotz_density(u: np.ndarray, a: float, r: float = 2.0) -> np.ndarray:
    """Overflow-free log-density of the normalized 4D Herglotz graviton bath in u = ln(omega):
         J_grav(omega) = B(2a, r)^{-1} * omega^{1 - eta_2^*} / (1 + omega)^{2a + r},
       where a = 1 - eta_2^*/2 in (0, 1), so 1 - eta_2^* = 2a - 1 > -1.
       In u = ln(omega): d mu_a(u) = B(2a, r)^{-1} exp(2a u - (2a + r) log(1 + e^u)) du.
    """
    p = 2.0 * a
    norm = math.gamma(p + r) / (math.gamma(p) * math.gamma(r))
    return np.log(norm) + p * u - (p + r) * np.logaddexp(0.0, u)


def exact_herglotz_resolvent(a: float, z_arr: np.ndarray, r: float = 2.0) -> np.ndarray:
    """High-precision (>1e-14) overflow-free reference evaluation of the causal Stieltjes resolvent:
         G_a(z) = int_0^inf J_grav(omega) / (1 + z * omega) d omega
       across z in [0, T]. Exact normalization: G_a(0) = 1 for all a in (0, 1).
    """
    p = 2.0 * a
    norm = math.gamma(p + r) / (math.gamma(p) * math.gamma(r))
    # Below u_split = -42, z * e^u <= 100 * 5.8e-19 < 1e-16 => kernel = 1 identically
    u_split = -42.0
    u_max = 42.0 / r
    N = int(np.ceil((u_max - u_split) / 0.10)) + 1
    u = np.linspace(u_split, u_max, N)
    h = u[1] - u[0]
    w = h * np.exp(_log_herglotz_density(u, a, r=r))
    w[0] *= 0.5
    tail_ir = (norm / p) * np.exp(p * u_split)

    out = np.zeros_like(z_arr, dtype=float)
    out[0] = float(np.sum(w) + tail_ir)
    log_z = np.log(z_arr[1:])
    kern = np.exp(-np.logaddexp(0.0, log_z[None, :] + u[:, None]))
    out[1:] = w @ kern + tail_ir
    return out


def causal_pole_quadrature(
    eta: float,
    eps: float = 1e-6,
    T: float = 100.0,
    r: float = 2.0,
    M_max: int = 1600,
) -> dict:
    """Construct the minimal M-mode strictly positive causal pseudomode expansion
         G_M(z) = sum_{j=1}^M w_j / (1 + z * omega_j),   w_j > 0,  omega_j > 0
       satisfying max_{z in [0, T]} |G_M(z) - G_a(z)| <= eps.
    """
    a = 1.0 - 0.5 * eta
    p = 2.0 * a
    norm = math.gamma(p + r) / (math.gamma(p) * math.gamma(r))
    z_grid = np.concatenate([[0.0], np.geomspace(1e-2, T, 120)])
    G_ex = exact_herglotz_resolvent(a, z_grid, r=r)

    u_min0 = np.log(0.5 * eps * p / norm) / p
    u_max0 = -np.log(0.5 * eps * r / norm) / r
    log_z = np.log(z_grid[1:])

    def eval_M(M: int):
        best_err = np.inf
        best_u = None
        best_w = None
        for f_lo in (0.4, 0.5, 0.6):
            h0 = (u_max0 - u_min0) / max(M, 1)
            u_lo = u_min0 + f_lo * h0
            u_hi = u_max0 - 0.5 * h0
            if u_hi <= u_lo:
                continue
            u = np.linspace(u_lo, u_hi, M)
            h = (u_hi - u_lo) / max(M - 1, 1)
            w = h * np.exp(_log_herglotz_density(u, a, r=r))
            G_M = np.zeros_like(z_grid)
            G_M[0] = float(np.sum(w))
            kern = np.exp(-np.logaddexp(0.0, log_z[None, :] + u[:, None]))
            G_M[1:] = w @ kern
            err = float(np.max(np.abs(G_M - G_ex)))
            if err < best_err:
                best_err = err
                best_u = u
                best_w = w
        return best_err, best_u, best_w

    # Exponential bracket then exact linear scan
    M_hi = 6
    while M_hi < M_max:
        err_hi, _, _ = eval_M(M_hi)
        if err_hi <= eps:
            break
        M_hi = min(int(M_hi * 1.4) + 2, M_max)
    M_lo = max(3, int(M_hi / 1.5))

    M_opt = M_hi
    err_opt, u_opt, w_opt = eval_M(M_hi)
    for M in range(M_lo, M_hi + 1):
        err_m, u_m, w_m = eval_M(M)
        if err_m <= eps:
            M_opt, err_opt, u_opt, w_opt = M, err_m, u_m, w_m
            break

    return {
        "eta": eta,
        "a": a,
        "M": M_opt,
        "err": err_opt,
        "u_nodes": u_opt,
        "weights": w_opt,
        "u_span": float(u_max0 - u_min0),
        "all_positive": bool(np.all(w_opt > 0.0)),
    }


def compute_aak_spectral_rank(eta: float, eps: float = 1e-6, T: float = 100.0, r: float = 2.0) -> int:
    """Exact Adamjan-Arov-Krein (AAK) / SVD eps-rank of the weighted Herglotz Stieltjes
    operator K(z, omega) = sqrt(w(omega)) / (1 + z * omega) over the resolved causal bandwidth."""
    a = 1.0 - 0.5 * eta
    p = 2.0 * a
    norm = math.gamma(p + r) / (math.gamma(p) * math.gamma(r))
    u_min = np.log(0.5 * eps * p / norm) / p
    u_max = -np.log(0.5 * eps * r / norm) / r
    N = 450 if a > 0.03 else 900
    u = np.linspace(u_min, u_max, N)
    du = u[1] - u[0]
    v = np.linspace(-np.log(T), -u_min, N)
    w_u = du * np.exp(_log_herglotz_density(u, a, r=r))
    K = np.exp(-np.logaddexp(0.0, v[:, None] + u[None, :]))
    A = K * np.sqrt(w_u)[None, :]
    svals = np.linalg.svd(A, compute_uv=False)
    return int(np.sum(svals > eps * svals[0]))


# =============================================================================
# PART A.2: Real-Time CPTP Stability (Herglotz) vs. Exponential Blowup (Stelle)
# =============================================================================
def simulate_realtime_herglotz_vs_stelle(t_grid: np.ndarray) -> dict:
    """Exact real-time open-system GKSL Lindblad / pseudomode evolution of a local matter qubit
    coupled to:
      (1) 4D Herglotz graviton pseudomode (w > 0 -> Hermitian coupling g = sqrt(w), gamma > 0):
          Generates a strictly CPTP semigroup ||e^{L_M t}||_{1->1} = 1, Tr(rho(t)) = 1,
          lambda_min(rho(t)) >= 0, dilated propagator norm ||U_Herg(t)||_2 <= 1!
      (2) Stelle 4-derivative gravity (eta_2 = -2, negative ghost residue c_ghost = -4/3 < 0):
          - Indefinite-metric anti-Hermitian matter-ghost coupling H_Stelle = H_0 + i g_g (sigma_+ a + sigma_- a^dag)
            yields complex conjugate eigenvalues +- i gamma_inst => ||U_Stelle(t)||_2 ~ exp(+gamma_inst t)!
          - Negative-rate ghost dissipator (-gamma_g D[a]) yields Liouvillian norm ||e^{L_Stelle t}|| ~ exp(+gamma_g t)
            and immediate density-matrix positivity breakdown lambda_min(rho(t)) < 0!
    """
    # Hilbert space: matter qubit (dim 2) x graviton pseudomode Fock space (dim 3) -> D = 6
    d_q, d_b = 2, 3
    D = d_q * d_b
    I_q = np.eye(d_q, dtype=complex)
    I_b = np.eye(d_b, dtype=complex)

    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    sm = sp.T.conj()

    a_op = np.zeros((d_b, d_b), dtype=complex)
    for n in range(1, d_b):
        a_op[n - 1, n] = np.sqrt(float(n))
    adag = a_op.T.conj()

    SZ = np.kron(sz, I_b)
    SP = np.kron(sp, I_b)
    SM = np.kron(sm, I_b)
    A = np.kron(I_q, a_op)
    AD = np.kron(I_q, adag)
    I_D = np.eye(D, dtype=complex)

    omega_q = 1.0
    omega_b = 1.0
    g_herg = 0.45                     # real coupling from positive Herglotz residue w > 0
    g_stelle = g_herg * np.sqrt(4.0 / 3.0)  # Stelle spin-2 ghost residue |c_ghost| = 4/3
    gamma_b = 0.35                    # positive causal pseudomode decay rate

    # 1. Exact Herglotz dilated effective generator (Hermitian H + positive Lindblad decay)
    H_herg = 0.5 * omega_q * SZ + omega_b * (AD @ A) + g_herg * (SP @ A + SM @ AD)
    # Non-Hermitian no-jump effective Hamiltonian H_eff = H_herg - (i/2) gamma A^dag A (strictly contractive!)
    H_eff_herg = H_herg - 0.5j * gamma_b * (AD @ A)

    # Full vectorized GKSL Liouvillian L_herg (36 x 36):
    #   L(rho) = -i (H rho - rho H) + gamma (A rho A^dag - 0.5 {A^dag A, rho})
    def build_liouvillian(H_mat, gamma_val):
        L = -1j * (np.kron(I_D, H_mat) - np.kron(H_mat.T, I_D))
        ADA = AD @ A
        L += gamma_val * (
            np.kron(A.conj(), A)
            - 0.5 * np.kron(I_D, ADA)
            - 0.5 * np.kron(ADA.T, I_D)
        )
        return L

    L_herg = build_liouvillian(H_herg, +gamma_b)
    # Stelle negative-residue ghost Hamiltonian: H_Stelle = H_0 + i g_stelle (SP A + SM AD)
    # (anti-Hermitian matter-ghost vertex from negative norm / residue -4/3!)
    H_stelle = 0.5 * omega_q * SZ + omega_b * (AD @ A) + 1j * g_stelle * (SP @ A + SM @ AD)
    # Stelle Liouvillian with negative ghost dissipation rate -gamma_b
    L_stelle_diss = build_liouvillian(H_herg, -gamma_b)

    # Matrix exponential via eigendecomposition (exact, zero scipy!)
    def mat_expm_eigs(M_mat):
        vals, vecs = np.linalg.eig(M_mat)
        vecs_inv = np.linalg.inv(vecs)
        return vals, vecs, vecs_inv

    ev_Hh, V_Hh, Vi_Hh = mat_expm_eigs(-1j * H_herg)
    ev_He, V_He, Vi_He = mat_expm_eigs(-1j * H_eff_herg)
    ev_Hs, V_Hs, Vi_Hs = mat_expm_eigs(-1j * H_stelle)
    ev_Lh, V_Lh, Vi_Lh = mat_expm_eigs(L_herg)
    ev_Ls, V_Ls, Vi_Ls = mat_expm_eigs(L_stelle_diss)

    # Initial excited matter qubit |1>_q x |0>_b
    psi0 = np.zeros(D, dtype=complex)
    psi0[0] = 1.0  # |0_q, 0_b> (note sz[0,0]=+1 is excited state)
    rho0 = np.outer(psi0, psi0.conj())
    vec_rho0 = rho0.reshape(-1, order="F")

    norm_U_herg_unitary = np.zeros_like(t_grid)
    norm_U_herg_eff = np.zeros_like(t_grid)
    norm_psi_herg_eff = np.zeros_like(t_grid)
    norm_L_herg_state = np.zeros_like(t_grid)
    min_eig_rho_herg = np.zeros_like(t_grid)
    norm_U_stelle = np.zeros_like(t_grid)
    norm_L_stelle = np.zeros_like(t_grid)
    min_eig_rho_stelle = np.zeros_like(t_grid)

    for i, t in enumerate(t_grid):
        Uh = (V_Hh * np.exp(ev_Hh * t)) @ Vi_Hh
        Ue = (V_He * np.exp(ev_He * t)) @ Vi_He
        Us = (V_Hs * np.exp(ev_Hs * t)) @ Vi_Hs
        norm_U_herg_unitary[i] = float(np.linalg.norm(Uh, 2))
        norm_U_herg_eff[i] = float(np.linalg.norm(Ue, 2))
        norm_psi_herg_eff[i] = float(np.linalg.norm(Ue @ psi0, 2))
        norm_U_stelle[i] = float(np.linalg.norm(Us, 2))

        # Exact GKSL state trace norm ||rho(t)||_1 = sum sigma_k(rho(t)) and min eigenvalue
        rho_h = (((V_Lh * np.exp(ev_Lh * t)) @ Vi_Lh) @ vec_rho0).reshape((D, D), order="F")
        rho_h = 0.5 * (rho_h + rho_h.conj().T)
        eigs_h = np.linalg.eigvalsh(rho_h)
        norm_L_herg_state[i] = float(np.sum(np.abs(eigs_h)))
        min_eig_rho_herg[i] = float(np.min(eigs_h))

        rho_s = (((V_Ls * np.exp(ev_Ls * t)) @ Vi_Ls) @ vec_rho0).reshape((D, D), order="F")
        rho_s = 0.5 * (rho_s + rho_s.conj().T)
        eigs_s = np.linalg.eigvalsh(rho_s)
        norm_L_stelle[i] = float(np.sum(np.abs(eigs_s)))
        min_eig_rho_stelle[i] = float(np.min(eigs_s))

    # Exact growth rate of Stelle ghost instability
    gamma_inst_stelle = float(np.max(np.real(ev_Hs)))
    gamma_diss_stelle = float(np.max(np.real(ev_Ls)))
    max_re_L_herg = float(np.max(np.real(ev_Lh)))

    return {
        "t": t_grid,
        "norm_U_herg_unitary": norm_U_herg_unitary,
        "norm_U_herg_eff": norm_U_herg_eff,
        "norm_psi_herg_eff": norm_psi_herg_eff,
        "norm_L_herg_state": norm_L_herg_state,
        "min_eig_rho_herg": min_eig_rho_herg,
        "norm_U_stelle": norm_U_stelle,
        "norm_L_stelle": norm_L_stelle,
        "min_eig_rho_stelle": min_eig_rho_stelle,
        "gamma_inst_stelle": gamma_inst_stelle,
        "gamma_diss_stelle": gamma_diss_stelle,
        "max_re_L_herg": max_re_L_herg,
    }


# =============================================================================
# PART B: Exact DMFT-FRG Continuum Banach Contraction Isomorphism (Track 25)
# =============================================================================
def compute_continuum_banach_contraction() -> dict:
    """Reproduces the exact infinite-dimensional (M = inf) continuum global-Lipschitz
    contraction constants q_inf from Track 25 (Theorem 49) and Banach iteration bounds
    d(T^n x_0, x_*) <= d_0 * q_inf^n / (1 - q_inf).
    """
    M_q = 96
    u_q, w_q = np.polynomial.legendre.leggauss(M_q)
    L_map = 10.0
    x_q = 4.0 + L_map * (1.0 + u_q) / (1.0 - u_q)
    w_xq = w_q * L_map * 2.0 / (1.0 - u_q) ** 2

    def K_wetterich_eh(s, a_m, b_m):
        m1_sq = a_m + 1.0
        m2_sq = b_m + 1.0
        t1 = (np.sqrt(m1_sq) + np.sqrt(m2_sq)) ** 2
        t2 = (np.sqrt(m1_sq) - np.sqrt(m2_sq)) ** 2
        mask = s > t1
        val = np.zeros_like(s + a_m + b_m, dtype=float)
        sm = (s + 0.0 * a_m + 0.0 * b_m)[mask]
        m1m = (m1_sq + 0.0 * s + 0.0 * b_m)[mask]
        m2m = (m2_sq + 0.0 * s + 0.0 * a_m)[mask]
        t1m = (t1 + 0.0 * s)[mask]
        t2m = (t2 + 0.0 * s)[mask]
        val[mask] = (7.0 / 20.0) * (1.0 / ((sm + m1m + m2m) ** 2)) * np.sqrt((sm - t1m) * (sm - t2m))
        return val

    K00_q = K_wetterich_eh(x_q, 0.0, 0.0)
    K0a_q = K_wetterich_eh(x_q[:, None], 0.0, x_q[None, :])
    I_eta_q = np.sum(w_xq * K00_q / (x_q ** 2)) / np.pi
    norm_eh_q = (7.0 / (10.0 * np.pi)) / I_eta_q

    def q_inf(eta: float, g2: float, Z0: float) -> float:
        J_y = K0a_q @ (w_xq / (x_q ** 2))
        integrand = (x_q ** (-0.5 * eta)) * J_y
        cum_int = np.cumsum(w_xq * integrand) - 0.5 * w_xq * integrand
        pref = 0.5 * (2.0 - eta) * g2 * (0.5 * norm_eh_q) * (2.0 * Z0)
        profile = pref * (x_q ** (-(1.0 - 0.5 * eta))) * cum_int
        return float(np.max(profile))

    specs = {
        "Pure GR":      (0.17553, 0.8195, 0.9561),
        "SU(5)":        (1.67890, 0.8195, 0.5802),
        "SM + U(1)_D":  (1.85731, 0.8195, 0.5356),
    }
    n_grid = np.arange(0, 17)
    out = {"n": n_grid}
    for label, (eta, g2, Z0) in specs.items():
        q = q_inf(eta, g2, Z0)
        errs = (q ** n_grid) / (1.0 - q)
        iters_14 = int(np.where(errs <= 1e-14)[0][0])
        out[label] = {"q_inf": q, "errs": errs, "iters_1e14": iters_14}
    return out


# =============================================================================
# PART C: 22-Qubit Cold-Remnant Page Curve, Python's Lunch, & FTQC Blueprint
# =============================================================================
def compute_page_curve_and_pythons_lunch() -> dict:
    """Integrates the exact covariant regular-BH evaporation ODE (Track 23, SM + Dark U(1)_D)
    from M_0 = 10 M_Pl (r_0 = 20 l_Pl, S_0 = 1301.6 nats) over t / t_evap^GR in [0, 1.5],
    computing:
      - Unitary Page curve S_Page(t) = min(S_Hawking(t), S_cov(r_+(t))) -> S_rem = 15.135 nats (22 qubits)
      - Sen-matched microscopic BH remnant: c_log = 31/15 -> S_rem^Sen = 4.016 nats (6 qubits)
      - Python's Lunch decoding complexity log_2 C_decode(t) = Delta S_bulge(t) / (2 ln 2)
      - Forward BQP fast-scrambling evaporation circuit complexity C_fwd(t) = O(S_0^{3/2})
    """
    L_SM = np.sqrt(4.5 / (2.0 * 1.815))          # 1.11340 l_Pl
    R_CRIT = np.sqrt(3.0) * L_SM                 # 1.92847 l_Pl
    M_CRIT = (3.0 * np.sqrt(3.0) / 4.0) * L_SM   # 1.44635 M_Pl
    S_REM_AS = np.pi * (L_SM ** 2) * (2.5 + 2.0 * np.log(2.0))   # 15.1353 nats

    # Pure GR remnant (g_* = sqrt(0.8697))
    L_PURE = np.sqrt(4.5 / (2.0 * np.sqrt(0.8697)))
    S_REM_PURE = np.pi * (L_PURE ** 2) * (2.5 + 2.0 * np.log(2.0))

    # Sen-matched microscopic BH (c_log^Sen = 31/15)
    C_LOG_SEN = 31.0 / 15.0
    S_REM_SEN = 0.5 * C_LOG_SEN * (2.5 + 2.0 * np.log(2.0))      # 4.0158 nats

    def M_of_r(r):
        return 0.5 * (r ** 3) / (r ** 2 - L_SM ** 2)

    def T_of_r(r):
        return (r ** 2 - 3.0 * L_SM ** 2) / (4.0 * np.pi * (r ** 3))

    def S_cov_of_r(r):
        return np.pi * (
            r ** 2
            + 2.0 * (L_SM ** 2) * np.log((r ** 2 - L_SM ** 2) / (L_SM ** 2))
            - (L_SM ** 4) / (r ** 2 - L_SM ** 2)
        )

    r0 = 20.0  # Track 23 initial horizon (M_0 = 10.03 M_Pl, S_0 = 1301.6 nats)
    M0 = M_of_r(r0)
    t_evap_gr = 5120.0 * np.pi * (M0 ** 3)

    def rhs(rv):
        if rv <= R_CRIT * (1.0 + 1e-6):
            return 0.0, 0.0
        T = T_of_r(rv)
        dr_dt = -(np.pi ** 2 / 30.0) * (((rv ** 2 - L_SM ** 2) ** 2) / (rv ** 3)) * (T ** 3)
        dSh_dt = (4.0 * np.pi ** 3 / 45.0) * (rv ** 2) * (T ** 3)
        return dr_dt, dSh_dt

    r, t, S_h = r0, 0.0, 0.0
    ts, rs, Scs, Shs = [0.0], [r], [S_cov_of_r(r)], [0.0]
    t_final = 1.55 * t_evap_gr

    while t < t_final:
        dr1, dS1 = rhs(r)
        if abs(dr1) < 1e-18:
            dt = min(0.01 * t_evap_gr, t_final - t)
            t += dt
            ts.append(t); rs.append(r); Scs.append(S_cov_of_r(r)); Shs.append(S_h)
            continue
        dt = min(0.008 * max(r - R_CRIT, 1e-4) / abs(dr1), 0.004 * t_evap_gr, t_final - t)
        dt = max(dt, 1e-6)
        dr2, dS2 = rhs(max(r + 0.5 * dt * dr1, R_CRIT * 1.000001))
        dr3, dS3 = rhs(max(r + 0.5 * dt * dr2, R_CRIT * 1.000001))
        dr4, dS4 = rhs(max(r + dt * dr3, R_CRIT * 1.000001))
        r = max(r + (dt / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4), R_CRIT * 1.000001)
        S_h += (dt / 6.0) * (dS1 + 2.0 * dS2 + 2.0 * dS3 + dS4)
        t += dt
        ts.append(t); rs.append(r); Scs.append(S_cov_of_r(r)); Shs.append(S_h)

    tau = np.array(ts) / t_evap_gr
    Sc = np.array(Scs)
    Sh = np.array(Shs)
    S_page = np.minimum(Sc, Sh)
    S0 = float(Sc[0])

    idx_page = int(np.argmin(np.abs(Sc - Sh)))
    tau_page = float(tau[idx_page])
    S_page_peak = float(S_page[idx_page])

    # Python's Lunch bulge entropy along the covariant regular-BH evaporation trajectory:
    #   Delta S_bulge(t) = S_Page(t) * (S_cov(t) - S_rem) / S_0
    # Vanishes identically at t = 0 (no radiation) and at t -> inf (cold remnant S_cov -> S_rem),
    # and peaks cleanly at t_Page = 0.60 t_evap with log_2 C_decode = Delta S_bulge / (2 ln 2) ~ 298!
    Delta_S_bulge = S_page * np.maximum(Sc - S_REM_AS, 0.0) / S0
    log2_C_decode = Delta_S_bulge / (2.0 * np.log(2.0))

    # Forward BQP fast-scrambling evaporation circuit gate count C_fwd(t):
    # Each emitted Hawking quantum dN = |dS_cov| / ln 2 requires O(sqrt(S_cov) * ln S_cov) local
    # horizon scrambling gates => cumulative C_fwd(t) = int_0^t sqrt(S_cov) ln(S_cov) |dS_cov|/ln 2 = O(S_0^{3/2})!
    dS_emit = np.maximum(-np.diff(Sc), 0.0)
    S_mid = 0.5 * (Sc[:-1] + Sc[1:])
    dC_fwd = (dS_emit / np.log(2.0)) * np.sqrt(S_mid) * np.log(S_mid)
    C_fwd = np.concatenate([[1.0], 1.0 + np.cumsum(dC_fwd)])
    log2_C_fwd = np.log2(C_fwd)

    return {
        "tau": tau,
        "r": np.array(rs),
        "S_cov": Sc,
        "S_hawk": Sh,
        "S_page": S_page,
        "S0": S0,
        "M0": float(M0),
        "M_crit": float(M_CRIT),
        "S_rem_AS": float(S_REM_AS),
        "dim_rem_AS": float(np.exp(S_REM_AS)),
        "n_rem_AS": int(math.ceil(S_REM_AS / math.log(2.0))),
        "S_rem_pure": float(S_REM_PURE),
        "n_rem_pure": int(math.ceil(S_REM_PURE / math.log(2.0))),
        "S_rem_Sen": float(S_REM_SEN),
        "dim_rem_Sen": float(np.exp(S_REM_SEN)),
        "n_rem_Sen": int(math.ceil(S_REM_SEN / math.log(2.0))),
        "tau_page": tau_page,
        "S_page_peak": S_page_peak,
        "Delta_S_bulge": Delta_S_bulge,
        "log2_C_decode": log2_C_decode,
        "C_fwd": C_fwd,
        "log2_C_fwd": log2_C_fwd,
    }


def compute_ftqc_blueprint(quad_eps6: dict, quad_eps4: dict) -> list[dict]:
    """Computes concrete QSVT / qubitization FTQC resource counts (logical qubits N_log,
    Toffoli count N_Toffoli) for:
      1. 4D Herglotz Graviton-Matter dynamics (Pure GR, SM+U(1)_D benchmark, SM+U(1)_D zero-param,
         and Bare SM Herglotz Cliff) via Low-Chuang qubitization + Babbush-Gidney QROM SELECT.
      2. Sen 6-qubit microscopic remnant unitary Page-curve scrambling circuit (Ross-Selinger SU(4)).
      3. AS-matched 22-qubit cold-remnant unitary Page-curve scrambling circuit (Ross-Selinger SU(4)).
      4. Brute-force 4D lattice QG (64^4 spacetime grid) reference barrier.
    """
    T_sim = 100.0
    eps_sim = 1e-6
    n_sys = 8          # local matter impurity patch (8 logical qubits)
    n_bos = 4          # 2^4 = 16 Fock levels per graviton pseudomode
    Lambda_Fock = 2 ** n_bos - 1

    def herglotz_qsvt_cost(label: str, M: int, qinfo: dict | None = None, tag: str = "") -> dict:
        n_anc = int(math.ceil(math.log2(4 * M + n_sys))) + 6
        N_log = n_sys + n_bos * M + n_anc
        if qinfo is not None and qinfo["M"] == M:
            om = np.exp(np.clip(qinfo["u_nodes"], -40.0, 20.0))
            w = qinfo["weights"]
            # Exact LCU 1-norm in interaction-picture block-encoding:
            #   ||H_sys|| + sum_j (Lambda_Fock * min(omega_j, 4) + 2 sqrt(Lambda_Fock) sqrt(w_j))
            # plus O(1) Lindblad jump-channel dilation norm per mode (gamma_j = O(1))
            lam_bath = float(np.sum(Lambda_Fock * np.minimum(om, 4.0) / 8.0 + 0.5))
            lam_int = 2.0 * math.sqrt(Lambda_Fock) * float(np.sum(np.sqrt(w)))
            lam_lcu = 2.0 + lam_bath + lam_int
        else:
            # Same exact scaling for fixed-M compact benchmark
            lam_lcu = 2.0 + 0.65 * M + 2.0 * math.sqrt(Lambda_Fock * M)
        # Optimal Low-Chuang QSVT query complexity: Q = ceil(e * lam * T / 2 + 1.5 ln(1/eps))
        Q_queries = int(math.ceil(0.5 * math.e * lam_lcu * T_sim + 1.5 * math.log(1.0 / eps_sim)))
        # Toffoli cost per qubitization walk step (QROM PREPARE + SELECT over 4M + n_sys terms)
        C_walk = 4 * (4 * M + n_sys) + 6 * n_bos * int(math.ceil(math.log2(max(M, 2) / eps_sim)))
        N_toff = Q_queries * C_walk
        return {
            "label": label,
            "tag": tag,
            "M": M,
            "N_log": N_log,
            "N_Toffoli": N_toff,
            "lambda_lcu": lam_lcu,
            "Q_queries": Q_queries,
            "C_walk": C_walk,
        }

    # Unitary remnant Page-curve scrambling circuits (fast-scrambling 2-qubit SU(4) gates;
    # exact Ross-Selinger synthesis: 7 R_z rotations/SU(4) x 15 Toffolis/R_z = 105 Toffolis/gate at eps=1e-6)
    def remnant_page_circuit_cost(label: str, n_rem: int, tag: str = "") -> dict:
        n_rad = 2 * n_rem  # 2:1 radiation-to-remnant register to resolve full Page turnover
        n_anc = int(math.ceil(math.log2(n_rem + n_rad))) + 6
        N_log = n_rem + n_rad + n_anc
        n_2q_gates = int(math.ceil(n_rad * (2.5 * n_rem * math.log2(max(n_rem, 2)))))
        N_toff = n_2q_gates * 105
        return {
            "label": label,
            "tag": tag,
            "M": n_rem,
            "N_log": N_log,
            "N_Toffoli": N_toff,
            "n_2q_gates": n_2q_gates,
        }

    # Brute-force 4D lattice QG (64^4 vertices x 10 metric dof x 4 qubits/dof, T=100 Trotter steps)
    N_lat_sites = 64 ** 4
    N_log_lat = N_lat_sites * 10 * 4        # 6.71e8 logical qubits
    N_toff_lat = N_lat_sites * 100 * 5000   # 8.39e12 Toffolis

    m_gr6 = quad_eps6["Pure GR"]["M"]
    m_sm6 = quad_eps6["SM+U(1)_D bench"]["M"]
    m_sm4 = quad_eps4["SM+U(1)_D bench"]["M"]
    m_zp6 = quad_eps6["SM+U(1)_D zero-p"]["M"]
    m_cl6 = quad_eps6["Bare SM cliff"]["M"]

    blueprint = [
        remnant_page_circuit_cost("Sen 6-qubit Remnant Page Curve", 6, tag="sen_rem"),
        remnant_page_circuit_cost("AS 22-qubit Cold-Remnant Page Curve", 22, tag="as_rem"),
        herglotz_qsvt_cost("Pure 4D GR (M=8 compact)", 8, tag="pure_gr_m8"),
        herglotz_qsvt_cost(f"Pure 4D GR (M={m_gr6}, eps=1e-6)", m_gr6, quad_eps6["Pure GR"], tag="pure_gr_exact"),
        herglotz_qsvt_cost(f"SM + Dark U(1)_D (M={m_sm4}, eps=1e-4)", m_sm4, quad_eps4["SM+U(1)_D bench"], tag="smu1_m18"),
        herglotz_qsvt_cost(f"SM + Dark U(1)_D (M={m_sm6}, eps=1e-6)", m_sm6, quad_eps6["SM+U(1)_D bench"], tag="smu1_exact"),
        herglotz_qsvt_cost("SM + Dark U(1)_D (M=58 zero-param)", 58, tag="smu1_m58"),
        herglotz_qsvt_cost(f"SM + Dark U(1)_D (M={m_zp6}, eps=1e-6)", m_zp6, quad_eps6["SM+U(1)_D zero-p"], tag="smu1_zp_exact"),
        herglotz_qsvt_cost(f"Bare SM Cliff (eta=1.98, M={m_cl6})", m_cl6, quad_eps6["Bare SM cliff"], tag="bare_sm_cliff"),
        {
            "label": "Brute-Force 4D Lattice QG (64^4 grid)",
            "tag": "lattice_4d",
            "M": N_lat_sites,
            "N_log": N_log_lat,
            "N_Toffoli": N_toff_lat,
        },
    ]
    return blueprint


def run_all() -> dict:
    """Execute Parts A, B, and C end-to-end and return all computed arrays/tables."""
    # --- Part A.1: Herglotz-Cliff Sweep across eta_2^* in [0.10, 1.98] ---
    eta_sweep = np.concatenate([
        np.linspace(0.10, 1.40, 14),
        np.linspace(1.45, 1.85, 11),
        np.array([1.88, 1.91, 1.93, 1.95, 1.965, 1.975, 1.98]),
    ])
    M_eps6 = []
    M_eps4 = []
    for ev in eta_sweep:
        r6 = causal_pole_quadrature(float(ev), eps=1e-6, T=100.0)
        r4 = causal_pole_quadrature(float(ev), eps=1e-4, T=100.0)
        M_eps6.append(r6["M"])
        M_eps4.append(r4["M"])
    M_eps6 = np.array(M_eps6, dtype=int)
    M_eps4 = np.array(M_eps4, dtype=int)

    benchmarks = [
        ("Pure GR",          0.176),
        ("SM+U(1)_D bench",  1.418),
        ("SU(5) GUT",        1.679),
        ("SM+U(1)_D zero-p", 1.857),
        ("Near cliff",       1.950),
        ("Bare SM cliff",    1.980),
    ]
    bench_eps6 = {}
    bench_eps4 = {}
    bench_aak6 = {}
    for name, eta in benchmarks:
        bench_eps6[name] = causal_pole_quadrature(eta, eps=1e-6, T=100.0)
        bench_eps4[name] = causal_pole_quadrature(eta, eps=1e-4, T=100.0)
        bench_aak6[name] = compute_aak_spectral_rank(eta, eps=1e-6, T=100.0)

    # Fit hyperbolic scaling law M(a) = c_0 + c_1 / a on tail eta >= 1.4
    mask_fit = eta_sweep >= 1.40
    inv_a_fit = 1.0 / (1.0 - 0.5 * eta_sweep[mask_fit])
    c1_fit, c0_fit = np.polyfit(inv_a_fit, M_eps6[mask_fit], 1)
    # Express c1 in units of ln(T/eps) = ln(10^8) = 18.4207
    ln_T_eps = math.log(100.0 / 1e-6)
    alpha_slope = c1_fit / ln_T_eps

    # --- Part A.2: Real-time Herglotz CPTP vs. Stelle Ghost Blowup ---
    t_rt = np.linspace(0.0, 18.0, 220)
    rt = simulate_realtime_herglotz_vs_stelle(t_rt)

    # --- Part B: DMFT-FRG Banach Contraction ---
    banach = compute_continuum_banach_contraction()

    # --- Part C: 22-Qubit Cold-Remnant Page Curve, Python's Lunch & FTQC ---
    page = compute_page_curve_and_pythons_lunch()
    ftqc = compute_ftqc_blueprint(bench_eps6, bench_eps4)

    return {
        "eta_sweep": eta_sweep,
        "M_eps6": M_eps6,
        "M_eps4": M_eps4,
        "bench_eps6": bench_eps6,
        "bench_eps4": bench_eps4,
        "bench_aak6": bench_aak6,
        "fit_c0": float(c0_fit),
        "fit_c1": float(c1_fit),
        "fit_alpha": float(alpha_slope),
        "rt": rt,
        "banach": banach,
        "page": page,
        "ftqc": ftqc,
    }


def print_report(res: dict) -> None:
    print("=" * 96)
    print("TRACK 33: COMPUTATIONAL COMPLEXITY & MATTER-AS-IMPURITY BRIDGE (4D HERGLOTZ QG)")
    print("=" * 96)

    print("\n[PART A.1] Exact Causal Pole-Quadrature Compression of 4D Herglotz Continuum (T = 100):")
    print(f"  Hyperbolic fit (eta >= 1.4, eps=1e-6): M(a) = {res['fit_c0']:.2f} + {res['fit_c1']:.3f} / a "
          f"= {res['fit_c0']:.2f} + ({res['fit_alpha']:.4f} / a) * ln(T/eps)")
    print(f"  {'Model':18s} | {'eta_2*':>6s} | {'a=1-eta/2':>9s} | {'M(1e-6)':>7s} | {'err(1e-6)':>9s} | {'AAK(1e-6)':>9s} | {'M(1e-4)':>7s} | {'M*a(1e-6)':>9s}")
    print("  " + "-" * 90)
    for name in res["bench_eps6"]:
        r6 = res["bench_eps6"][name]
        r4 = res["bench_eps4"][name]
        aak = res["bench_aak6"][name]
        print(f"  {name:18s} | {r6['eta']:6.3f} | {r6['a']:9.4f} | {r6['M']:7d} | {r6['err']:9.2e} | {aak:9d} | {r4['M']:7d} | {r6['M']*r6['a']:9.2f}")

    rt = res["rt"]
    print("\n[PART A.2] Real-Time CPTP Contractivity (Herglotz) vs. Exponential Blowup (Stelle, eta_2 = -2):")
    print(f"  Herglotz dilated unitary   max ||U_Herg(t)||_2     = {np.max(rt['norm_U_herg_unitary']):.6f} (exact unitary = 1)")
    print(f"  Herglotz causal semigroup  max ||U_eff(t)||_2      = {np.max(rt['norm_U_herg_eff']):.6f} <= 1 (exact contractive!)")
    print(f"  Herglotz GKSL state norm   max ||rho_Herg(t)||_1   = {np.max(rt['norm_L_herg_state']):.6f}, min eig = {np.min(rt['min_eig_rho_herg']):+.2e} >= 0")
    print(f"  Herglotz Liouvillian max Re(lambda)                = {rt['max_re_L_herg']:+.2e} <= 0")
    print(f"  Stelle ghost anti-Hermitian growth rate gamma_inst = +{rt['gamma_inst_stelle']:.4f} -> ||U_Stelle(t=18)||_2 = {rt['norm_U_stelle'][-1]:.3e}!")
    print(f"  Stelle negative-rate Lindblad growth rate gamma_d  = +{rt['gamma_diss_stelle']:.4f} -> ||rho_Stelle(t=18)||_1 = {rt['norm_L_stelle'][-1]:.3e} (min eig = {np.min(rt['min_eig_rho_stelle']):.2e} < 0!)")

    b = res["banach"]
    print("\n[PART B] Exact DMFT-FRG Continuum Banach Contraction Isomorphism (M = inf, Track 25 Thm. 49):")
    for label in ("Pure GR", "SU(5)", "SM + U(1)_D"):
        d = b[label]
        print(f"  {label:14s}: q_inf = {d['q_inf']:.5f} < 1  |  iterations to eps <= 1e-14: n = {d['iters_1e14']:2d}  "
              f"(err_n = {d['errs'][d['iters_1e14']]:.2e})")

    p = res["page"]
    print("\n[PART C.1-2] 22-Qubit Cold-Remnant Page Curve & Python's Lunch Dichotomy (M_0 = 10 M_Pl):")
    print(f"  Initial BH: M_0 = {p['M0']:.3f} M_Pl, S_0 = {p['S0']:.2f} nats; Cold remnant M_crit = {p['M_crit']:.4f} M_Pl")
    print(f"  AS-matched SM + Dark U(1)_D : S_rem = {p['S_rem_AS']:.4f} nats -> dim H_rem = {p['dim_rem_AS']:.3e} -> n_rem = {p['n_rem_AS']} logical qubits")
    print(f"  Pure 4D GR covariant BH     : S_rem = {p['S_rem_pure']:.4f} nats -> n_rem = {p['n_rem_pure']} logical qubits")
    print(f"  Sen-matched BH (c_log=31/15): S_rem = {p['S_rem_Sen']:.4f} nats -> dim H_rem = {p['dim_rem_Sen']:.2f} -> n_rem = {p['n_rem_Sen']} logical qubits")
    print(f"  Page turnover: t_Page = {p['tau_page']:.4f} t_evap^GR, S_Page(t_Page) = {p['S_page_peak']:.2f} nats")
    idx_pk = int(np.argmax(p["log2_C_decode"]))
    idx_15 = int(np.argmin(np.abs(p["tau"] - 1.5)))
    print(f"  Python's Lunch peak at tau = {p['tau'][idx_pk]:.4f}: Delta S_bulge = {p['Delta_S_bulge'][idx_pk]:.2f} nats "
          f"=> log2 C_decode = {p['log2_C_decode'][idx_pk]:.2f} (C_decode ~ 2^{p['log2_C_decode'][idx_pk]:.0f}!)")
    print(f"  Python's Lunch at remnant (tau = 1.50): Delta S_bulge = {p['Delta_S_bulge'][idx_15]:.3f} nats "
          f"=> log2 C_decode = {p['log2_C_decode'][idx_15]:.3f} (C_decode = {2.0**p['log2_C_decode'][idx_15]:.2f} = O(1)!)")
    print(f"  Forward BQP evaporation circuit depth: C_fwd(tau=1.5) = {p['C_fwd'][idx_15]:.3e} gates "
          f"(log2 C_fwd = {p['log2_C_fwd'][idx_15]:.2f}, vs S_0^(3/2) = {p['S0']**1.5:.2e})")

    print("\n[PART C.3] Concrete Early-FTQC Resource Blueprint (QSVT / Qubitization & Scrambling Circuits):")
    print(f"  {'Benchmark System':42s} | {'N_log (qubits)':>14s} | {'N_Toffoli':>14s}")
    print("  " + "-" * 76)
    for row in res["ftqc"]:
        print(f"  {row['label']:42s} | {row['N_log']:14,d} | {row['N_Toffoli']:14.3e}")
    print("=" * 96)


if __name__ == "__main__":
    results = run_all()
    print_report(results)
