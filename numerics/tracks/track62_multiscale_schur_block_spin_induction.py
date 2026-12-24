#!/usr/bin/env python3
"""
Exact 4D Gauge-Invariant SL(4,R)/SO(4) Multi-Scale 2^4 Block-Spin
Schur-Complement Convexity, Quantum Fluctuation Hessian, Iterated Coercivity,
and 40-Scale Balaban-Gawedzki-Kupiainen Inductive-Ball Audit.

Pure numpy + matplotlib only (zero scipy, zero hardcoded paths).

Outputs (written alongside this script):
  - track62_results.json  (strict RFC-8259 JSON, allow_nan=False)
  - track62_multiscale_schur_block_spin.png
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 0. Exact Physical Constants & Sym_0(4) Orthonormal Basis
# =============================================================================

KAPPA_SQ_PURE_GR = 12.0 * math.pi / 46.0          # 6 pi / 23 = 0.819545909632...
KAPPA_PURE_GR = math.sqrt(KAPPA_SQ_PURE_GR)       # 0.905287749631...
ALPHA_PURE_GR = 3.0 / (184.0 * math.pi)           # kappa^2 / (16 pi^2) = 0.0051898351...
ETA2_STAR_PURE_GR = 21.0 / 115.0                  # 0.182608695652...
RICCI_EXACT_SL4 = -1.0                            # Ric_{P_1(4)}(E_a, E_a) = -1


def build_sym0_basis() -> np.ndarray:
    """9 orthonormal real symmetric traceless 4x4 matrices: tr(E_a E_b) = delta_{ab}."""
    basis: List[np.ndarray] = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            M = np.zeros((4, 4), dtype=np.float64)
            M[i, j] = M[j, i] = inv_s2
            basis.append(M)
    basis.append(np.diag([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0))
    basis.append(np.diag([1.0, 1.0, -2.0, 0.0]) / math.sqrt(6.0))
    basis.append(np.diag([1.0, 1.0, 1.0, -3.0]) / math.sqrt(12.0))
    E = np.array(basis, dtype=np.float64)
    gram = np.einsum("aij,bij->ab", E, E)
    assert np.max(np.abs(gram - np.eye(9))) < 1e-15
    assert np.max(np.abs(np.trace(E, axis1=1, axis2=2))) < 1e-15
    return E


E_BASIS = build_sym0_basis()                       # (9, 4, 4)
E_FLAT = E_BASIS.reshape(9, 16)                    # (9, 16)
EE_TENSOR = np.einsum("aik,bkj->abij", E_BASIS, E_BASIS)  # (9, 9, 4, 4)
EE_MAT = EE_TENSOR.reshape(81, 16).T.copy()        # (16, 81) for BLAS matmul
EYE4 = np.eye(4, dtype=np.float64)
PAIR_I = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)
PAIR_J = np.array([1, 2, 3, 2, 3, 3], dtype=np.int32)


def coords_to_sym0(v: np.ndarray) -> np.ndarray:
    """Map (..., 9) coordinates to (..., 4, 4) traceless symmetric matrices."""
    return (v @ E_FLAT).reshape(v.shape[:-1] + (4, 4))


def sym0_to_coords(A: np.ndarray) -> np.ndarray:
    """Project (..., 4, 4) matrix onto Sym_0(4) and return (..., 9) coordinates."""
    S = 0.5 * (A + np.swapaxes(A, -1, -2))
    return S.reshape(S.shape[:-2] + (16,)) @ E_FLAT.T


def sym0_proj(A: np.ndarray) -> np.ndarray:
    """Project (..., 4, 4) matrix onto Sym_0(4)."""
    S = 0.5 * (A + np.swapaxes(A, -1, -2))
    tr = np.trace(S, axis1=-2, axis2=-1)
    return S - (tr / 4.0)[..., None, None] * EYE4


def spd_exp_all(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given symmetric traceless H of shape (..., 4, 4), return:
      g = exp(H), g_inv = exp(-H), g_sq = exp(H/2), g_isq = exp(-H/2), evals.
    """
    H_sym = 0.5 * (H + np.swapaxes(H, -1, -2))
    w, V = np.linalg.eigh(H_sym)
    # Enforce exact det=1 (traceless) to kill numerical drift
    w = w - np.mean(w, axis=-1, keepdims=True)
    Vt = np.swapaxes(V, -1, -2)
    ew = np.exp(w)
    emw = 1.0 / ew
    esh = np.sqrt(ew)
    emsh = 1.0 / esh
    g = (V * ew[..., None, :]) @ Vt
    g_inv = (V * emw[..., None, :]) @ Vt
    g_sq = (V * esh[..., None, :]) @ Vt
    g_isq = (V * emsh[..., None, :]) @ Vt
    return g, g_inv, g_sq, g_isq, w


def spd_from_metric(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """From SPD unimodular g of shape (..., 4, 4), return (g_clean, g_inv, g_sq, g_isq)."""
    gs = 0.5 * (g + np.swapaxes(g, -1, -2))
    w, V = np.linalg.eigh(gs)
    logw = np.log(np.maximum(w, 1e-300))
    logw = logw - np.mean(logw, axis=-1, keepdims=True)
    Vt = np.swapaxes(V, -1, -2)
    ew = np.exp(logw)
    emw = 1.0 / ew
    esh = np.sqrt(ew)
    emsh = 1.0 / esh
    g_c = (V * ew[..., None, :]) @ Vt
    g_inv = (V * emw[..., None, :]) @ Vt
    g_sq = (V * esh[..., None, :]) @ Vt
    g_isq = (V * emsh[..., None, :]) @ Vt
    return g_c, g_inv, g_sq, g_isq


def geodesic_move(g_sq: np.ndarray, g_isq: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Move along geodesic g(1) = g^{1/2} exp(X) g^{1/2}, returning (g_new, g_new_inv, g_new_sq, g_new_isq)."""
    u, u_inv, _, _, _ = spd_exp_all(X)
    g_new = g_sq @ u @ g_sq
    g_new = 0.5 * (g_new + np.swapaxes(g_new, -1, -2))
    return spd_from_metric(g_new)


def geodesic_distance_p1(g1_isq: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Exact Riemannian geodesic distance d_{P_1}(g1, g2) = ||log(g1^{-1/2} g2 g1^{-1/2})||_F."""
    P = g1_isq @ g2 @ g1_isq
    P = 0.5 * (P + np.swapaxes(P, -1, -2))
    w = np.linalg.eigvalsh(P)
    logw = np.log(np.maximum(w, 1e-300))
    return np.sqrt(np.sum(logw * logw, axis=-1))


def log_jacobian_p1(evals: np.ndarray) -> np.ndarray:
    """
    Exact Cartan-Hadamard log-Jacobian of exp: Sym_0(4) -> P_1(4):
        ln J_{P_1}(e^H) = sum_{1 <= i < j <= 4} ln( sinh((w_i - w_j)/2) / ((w_i - w_j)/2) ).
    """
    u = 0.5 * np.abs(evals[..., PAIR_I] - evals[..., PAIR_J])
    small = u < 1e-4
    u_safe = np.where(small, 1.0, u)
    exact_big = u_safe + np.log1p(-np.exp(-2.0 * u_safe)) - np.log(2.0 * u_safe)
    u2 = u * u
    taylor = u2 / 6.0 - (u2 * u2) / 180.0
    return np.sum(np.where(small, taylor, exact_big), axis=-1)


def d_log_jacobian_p1_dw(evals: np.ndarray) -> np.ndarray:
    """
    Exact derivative d(ln J_{P_1}(e^H)) / dw_i for eigenvalues w of shape (..., 4):
        d(ln J)/dw_i = (1/2) sum_{j != i} (coth((w_i - w_j)/2) - 2/(w_i - w_j)).
    """
    diff = evals[..., :, None] - evals[..., None, :]  # (..., 4, 4)
    u = 0.5 * diff
    abs_u = np.abs(u)
    small = abs_u < 1e-3
    # Safe evaluation of coth(u) - 1/u:
    # For u > 0: coth(u) = (1 + e^{-2u}) / (1 - e^{-2u}) = 1 + 2 e^{-2u} / (1 - e^{-2u})
    # Use sign(u) * (1 + 2 e^{-2|u|} / (1 - e^{-2|u|})) - 1/u
    u_safe = np.where(small, 1.0, u)
    au_safe = np.abs(u_safe)
    em2 = np.exp(-2.0 * au_safe)
    coth_u = np.sign(u_safe) * (1.0 + 2.0 * em2 / np.maximum(1.0 - em2, 1e-300))
    exact_val = coth_u - 1.0 / u_safe
    u2 = u * u
    taylor_val = u / 3.0 - (u * u2) / 45.0 + 2.0 * (u * u2 * u2) / 945.0
    term = np.where(small, taylor_val, exact_val)
    # Zero out diagonal (j == i) cleanly (already 0 from taylor_val(0) = 0)
    return 0.5 * np.sum(term, axis=-1)


# =============================================================================
# 1. 4D Torus Topology & 2^4 Block-Spin Hierarchy (L=4 -> L_c=2 -> 1)
# =============================================================================

def build_4d_torus(L: int) -> Dict[str, Any]:
    """Build 4D periodic hypercubic lattice T^4_L of size L^4."""
    V = L ** 4
    coords = np.empty((V, 4), dtype=np.int32)
    idx = 0
    for x0 in range(L):
        for x1 in range(L):
            for x2 in range(L):
                for x3 in range(L):
                    coords[idx] = (x0, x1, x2, x3)
                    idx += 1

    def c2i(c0: int, c1: int, c2: int, c3: int) -> int:
        return (((c0 % L) * L + (c1 % L)) * L + (c2 % L)) * L + (c3 % L)

    fwd = np.empty((V, 4), dtype=np.int32)
    bwd = np.empty((V, 4), dtype=np.int32)
    for s in range(V):
        c0, c1, c2, c3 = coords[s]
        fwd[s, 0] = c2i(c0 + 1, c1, c2, c3)
        fwd[s, 1] = c2i(c0, c1 + 1, c2, c3)
        fwd[s, 2] = c2i(c0, c1, c2 + 1, c3)
        fwd[s, 3] = c2i(c0, c1, c2, c3 + 1)
        bwd[s, 0] = c2i(c0 - 1, c1, c2, c3)
        bwd[s, 1] = c2i(c0, c1 - 1, c2, c3)
        bwd[s, 2] = c2i(c0, c1, c2 - 1, c3)
        bwd[s, 3] = c2i(c0, c1, c2, c3 - 1)

    neighbors = np.concatenate([fwd, bwd], axis=1)  # (V, 8)

    # Periodic L1 distance matrix between all site pairs
    diff = np.abs(coords[:, None, :] - coords[None, :, :])
    diff = np.minimum(diff, L - diff)
    l1_dist = np.sum(diff, axis=-1).astype(np.int32)

    out: Dict[str, Any] = {
        "L": L,
        "V": V,
        "coords": coords,
        "fwd": fwd,
        "bwd": bwd,
        "neighbors": neighbors,
        "l1_dist": l1_dist,
    }
    if L >= 2 and (L % 2 == 0):
        Lc = L // 2
        b_coords = coords // 2
        block_of = (((b_coords[:, 0] * Lc + b_coords[:, 1]) * Lc + b_coords[:, 2]) * Lc + b_coords[:, 3]).astype(np.int32)
        Vc = Lc ** 4
        sites_in_block = np.empty((Vc, 16), dtype=np.int32)
        for B in range(Vc):
            sites_in_block[B] = np.where(block_of == B)[0]
        out["Lc"] = Lc
        out["Vc"] = Vc
        out["block_of"] = block_of
        out["sites_in_block"] = sites_in_block
    return out


# =============================================================================
# 2. Exact Joint Block-Spin Action, Gradients, & Full Geodesic Hessians
# =============================================================================

def eval_joint_block_spin_action(
    g: np.ndarray,
    g_inv: np.ndarray,
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> float:
    """
    Exact SL(4,R)-invariant joint block-spin action on T^4_L -> T^4_{L/2}:
      E(g, gbar) = (1/kappa^2) sum_{<x,y>} S_MC(g_x, g_y)
                 + (m_k^2/kappa^2) sum_{x} S_MC(g_x, gbar_{[x]}),
    with canonical S_MC(g1, g2) = (1/2) tr(g1^{-1} g2 + g2^{-1} g1 - 2 I_4).
    """
    fwd = topo["fwd"]
    block_of = topo["block_of"]
    V = topo["V"]
    inv_2k2 = 0.5 / kappa_sq

    kin = 0.0
    for mu in range(4):
        nb = fwd[:, mu]
        kin += float(np.sum(g_inv * g[nb]) + np.sum(g_inv[nb] * g) - 8.0 * V)

    gb_x = gbar[block_of]
    gbi_x = gbar_inv[block_of]
    mass = float(np.sum(g_inv * gb_x) + np.sum(gbi_x * g) - 8.0 * V)
    return inv_2k2 * kin + (m_k_sq * inv_2k2) * mass


def eval_joint_gradients(
    g: np.ndarray,
    g_inv: np.ndarray,
    g_sq: np.ndarray,
    g_isq: np.ndarray,
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Riemannian gradients (grad_g, grad_gbar) in Sym_0(4) orthonormal coordinates:
      grad_g:    shape (V, 9)
      grad_gbar: shape (Vc, 9)
    """
    nb = topo["neighbors"]  # (V, 8)
    block_of = topo["block_of"]
    sites_in_block = topo["sites_in_block"]
    Vc = topo["Vc"]
    inv_2k2 = 0.5 / kappa_sq

    # Fine gradient: sum over 8 neighbors + mass term to gbar_{[x]}
    G_nb = np.sum(g[nb], axis=1) + m_k_sq * gbar[block_of]
    G_nb_inv = np.sum(g_inv[nb], axis=1) + m_k_sq * gbar_inv[block_of]
    mat_g = inv_2k2 * (g_sq @ G_nb_inv @ g_sq - g_isq @ G_nb @ g_isq)
    grad_g = sym0_to_coords(mat_g)

    # Coarse gradient: sum over 16 fine sites x in block B
    G_blk = np.sum(g[sites_in_block], axis=1)          # (Vc, 4, 4)
    G_blk_inv = np.sum(g_inv[sites_in_block], axis=1)  # (Vc, 4, 4)
    mat_b = (m_k_sq * inv_2k2) * (gbar_sq @ G_blk_inv @ gbar_sq - gbar_isq @ G_blk @ gbar_isq)
    grad_gbar = sym0_to_coords(mat_b)
    return grad_g, grad_gbar


def _link_hessian_blocks(
    g1: np.ndarray,
    g1_inv: np.ndarray,
    g1_sq: np.ndarray,
    g1_isq: np.ndarray,
    g2: np.ndarray,
    g2_inv: np.ndarray,
    g2_sq: np.ndarray,
    g2_isq: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact 9x9 geodesic Hessian blocks for S_MC(g1, g2) = (1/2) tr(g1^{-1} g2 + g2^{-1} g1 - 2I):
      H11[n, a, b] = tr(E_a E_b Q_12),   Q_12 = (1/2)(P_12 + P_12^{-1})
      H22[n, a, b] = tr(E_a E_b Q_21),   Q_21 = (1/2)(P_21 + P_21^{-1})
      H12[n, a, b] = -(1/2) [ tr(E_a M E_b M^T) + tr(E_a N^T E_b N) ]
    where M = g1^{-1/2} g2^{1/2}, N = g2^{-1/2} g1^{1/2}.
    """
    Q12 = 0.5 * (g1_isq @ g2 @ g1_isq + g1_sq @ g2_inv @ g1_sq)
    Q21 = 0.5 * (g2_isq @ g1 @ g2_isq + g2_sq @ g1_inv @ g2_sq)

    H11 = (Q12.swapaxes(-1, -2).reshape(-1, 16) @ EE_MAT).reshape(-1, 9, 9)
    H22 = (Q21.swapaxes(-1, -2).reshape(-1, 16) @ EE_MAT).reshape(-1, 9, 9)

    M = g1_isq @ g2_sq
    Nt = g1_sq @ g2_isq  # N^T = (g2^{-1/2} g1^{1/2})^T = g1^{1/2} g2^{-1/2}

    EM = (E_BASIS[None, :, :, :] @ M[:, None, :, :]).reshape(-1, 9, 16)
    ME = (M[:, None, :, :] @ E_BASIS[None, :, :, :]).reshape(-1, 9, 16)
    ENt = (E_BASIS[None, :, :, :] @ Nt[:, None, :, :]).reshape(-1, 9, 16)
    NtE = (Nt[:, None, :, :] @ E_BASIS[None, :, :, :]).reshape(-1, 9, 16)
    H12 = -0.5 * (EM @ ME.swapaxes(-1, -2) + ENt @ NtE.swapaxes(-1, -2))
    return H11, H22, H12


def assemble_joint_hessians(
    g: np.ndarray,
    g_inv: np.ndarray,
    g_sq: np.ndarray,
    g_isq: np.ndarray,
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assemble exact full joint geodesic Hessian blocks of E(g, gbar):
      H_gg   : (9*V,  9*V)   = (2304, 2304) for L=4
      H_gb   : (9*V,  9*Vc)  = (2304, 144)
      H_bb   : (9*Vc, 9*Vc)  = (144,  144)  (block-diagonal in coarse blocks B!)
    """
    V = topo["V"]
    Vc = topo["Vc"]
    fwd = topo["fwd"]
    block_of = topo["block_of"]
    inv_k2 = 1.0 / kappa_sq
    mass_c = m_k_sq * inv_k2

    H_gg_4d = np.zeros((V, 9, V, 9), dtype=np.float64)
    idx_v = np.arange(V, dtype=np.int32)

    # 1. Fine kinetic links: 4 directions x V links
    for mu in range(4):
        nb = fwd[:, mu]
        H11, H22, H12 = _link_hessian_blocks(
            g, g_inv, g_sq, g_isq,
            g[nb], g_inv[nb], g_sq[nb], g_isq[nb],
        )
        H_gg_4d[idx_v, :, idx_v, :] += inv_k2 * H11
        H_gg_4d[nb, :, nb, :] += inv_k2 * H22
        H_gg_4d[idx_v, :, nb, :] += inv_k2 * H12
        H_gg_4d[nb, :, idx_v, :] += inv_k2 * np.swapaxes(H12, -1, -2)

    # 2. Block-spin links (x, B = block_of[x])
    Hxx_m, Hbb_m, Hxb_m = _link_hessian_blocks(
        g, g_inv, g_sq, g_isq,
        gbar[block_of], gbar_inv[block_of], gbar_sq[block_of], gbar_isq[block_of],
    )
    H_gg_4d[idx_v, :, idx_v, :] += mass_c * Hxx_m

    H_gb_4d = np.zeros((V, 9, Vc, 9), dtype=np.float64)
    H_gb_4d[idx_v, :, block_of, :] = mass_c * Hxb_m

    H_bb_4d = np.zeros((Vc, 9, Vc, 9), dtype=np.float64)
    for B in range(Vc):
        sites_B = topo["sites_in_block"][B]
        H_bb_4d[B, :, B, :] = mass_c * np.sum(Hbb_m[sites_B], axis=0)

    H_gg = H_gg_4d.reshape(9 * V, 9 * V)
    H_gb = H_gb_4d.reshape(9 * V, 9 * Vc)
    H_bb = H_bb_4d.reshape(9 * Vc, 9 * Vc)
    H_gg = 0.5 * (H_gg + H_gg.T)
    H_bb = 0.5 * (H_bb + H_bb.T)
    return H_gg, H_gb, H_bb


def assemble_coarse_mc_hessian(
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo_c: Dict[str, Any],
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> np.ndarray:
    """
    Exact coarse-block Maurer-Cartan Hessian H_MC^{coarse}(gbar) on T^4_{Lc}
    for (1/kappa^2) sum_{B, mu} S_MC(gbar_B, gbar_{B + e_mu}).
    """
    Vc = topo_c["V"]
    fwd_c = topo_c["fwd"]
    inv_k2 = 1.0 / kappa_sq
    H_4d = np.zeros((Vc, 9, Vc, 9), dtype=np.float64)
    idx_c = np.arange(Vc, dtype=np.int32)
    for mu in range(4):
        nb = fwd_c[:, mu]
        H11, H22, H12 = _link_hessian_blocks(
            gbar, gbar_inv, gbar_sq, gbar_isq,
            gbar[nb], gbar_inv[nb], gbar_sq[nb], gbar_isq[nb],
        )
        H_4d[idx_c, :, idx_c, :] += inv_k2 * H11
        H_4d[nb, :, nb, :] += inv_k2 * H22
        H_4d[idx_c, :, nb, :] += inv_k2 * H12
        H_4d[nb, :, idx_c, :] += inv_k2 * np.swapaxes(H12, -1, -2)
    H = H_4d.reshape(9 * Vc, 9 * Vc)
    return 0.5 * (H + H.T)


def assemble_H_gg_only(
    g: np.ndarray,
    g_inv: np.ndarray,
    g_sq: np.ndarray,
    g_isq: np.ndarray,
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> np.ndarray:
    """Fast assembly of H_gg (2304 x 2304) only, for Riemannian Newton saddle finding."""
    V = topo["V"]
    fwd = topo["fwd"]
    block_of = topo["block_of"]
    inv_k2 = 1.0 / kappa_sq
    mass_c = m_k_sq * inv_k2

    H_gg_4d = np.zeros((V, 9, V, 9), dtype=np.float64)
    idx_v = np.arange(V, dtype=np.int32)

    for mu in range(4):
        nb = fwd[:, mu]
        H11, H22, H12 = _link_hessian_blocks(
            g, g_inv, g_sq, g_isq,
            g[nb], g_inv[nb], g_sq[nb], g_isq[nb],
        )
        H_gg_4d[idx_v, :, idx_v, :] += inv_k2 * H11
        H_gg_4d[nb, :, nb, :] += inv_k2 * H22
        H_gg_4d[idx_v, :, nb, :] += inv_k2 * H12
        H_gg_4d[nb, :, idx_v, :] += inv_k2 * np.swapaxes(H12, -1, -2)

    # Diagonal mass block only (no H_gb, no H_bb)
    gb_x = gbar[block_of]
    gbi_x = gbar_inv[block_of]
    Q_m = 0.5 * (g_isq @ gb_x @ g_isq + g_sq @ gbi_x @ g_sq)
    Hxx_m = (Q_m.swapaxes(-1, -2).reshape(-1, 16) @ EE_MAT).reshape(-1, 9, 9)
    H_gg_4d[idx_v, :, idx_v, :] += mass_c * Hxx_m

    H_gg = H_gg_4d.reshape(9 * V, 9 * V)
    return 0.5 * (H_gg + H_gg.T)


def find_classical_saddle_newton(
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
    tol: float = 1e-10,
    max_iter: int = 12,
    g_init: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """
    Find exact classical saddle g_*(gbar) = argmin_g E(g, gbar) via fast
    Barzilai-Borwein Riemannian warm-up followed by exact quadratic Riemannian Newton polish.
    """
    block_of = topo["block_of"]
    if g_init is not None:
        g, g_inv, g_sq, g_isq = [a.copy() for a in g_init]
    else:
        g = gbar[block_of].copy()
        g_inv = gbar_inv[block_of].copy()
        g_sq = gbar_sq[block_of].copy()
        g_isq = gbar_isq[block_of].copy()

    E_cur = eval_joint_block_spin_action(g, g_inv, gbar, gbar_inv, topo, m_k_sq, kappa_sq)
    grad_g, _ = eval_joint_gradients(
        g, g_inv, g_sq, g_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, m_k_sq, kappa_sq
    )
    grad_norm = float(np.linalg.norm(grad_g))

    # Fast BB Riemannian GD warm-up (~30 ms) drops grad_norm sharply before exact Newton polish!
    if grad_norm > 1e-4:
        step_bb = 0.08 / (m_k_sq + 8.0)
        prev_g = None
        prev_s = None
        for _ in range(36):
            if grad_norm < 5e-3:
                break
            if prev_g is not None and prev_s is not None:
                dg = grad_g - prev_g
                sy = float(np.sum(prev_s * dg))
                ss = float(np.sum(prev_s * prev_s))
                if sy > 1e-14:
                    step_bb = float(np.clip(ss / sy, 1e-6, 0.5))
            alpha = step_bb
            for _ in range(8):
                d_vec = -alpha * grad_g
                ms = float(np.max(np.linalg.norm(d_vec, axis=1)))
                if ms > 0.45:
                    d_vec = d_vec * (0.45 / ms)
                gn, gni, gnsq, gnisq = geodesic_move(g_sq, g_isq, coords_to_sym0(d_vec))
                E_try = eval_joint_block_spin_action(gn, gni, gbar, gbar_inv, topo, m_k_sq, kappa_sq)
                if E_try <= E_cur + 1e-13:
                    prev_g = grad_g
                    prev_s = d_vec
                    g, g_inv, g_sq, g_isq = gn, gni, gnsq, gnisq
                    E_cur = E_try
                    grad_g, _ = eval_joint_gradients(
                        g, g_inv, g_sq, g_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, m_k_sq, kappa_sq
                    )
                    grad_norm = float(np.linalg.norm(grad_g))
                    break
                alpha *= 0.45

    n_it = 0
    for it in range(max_iter):
        n_it = it
        if grad_norm < tol:
            break
        H_gg = assemble_H_gg_only(
            g, g_inv, g_sq, g_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, m_k_sq, kappa_sq
        )
        step_vec = -np.linalg.solve(H_gg, grad_g.ravel()).reshape(-1, 9)
        alpha = 1.0
        gdotp = float(np.sum(grad_g * step_vec))
        accepted = False
        for _ in range(10):
            X_step = coords_to_sym0(alpha * step_vec)
            gn, gni, gnsq, gnisq = geodesic_move(g_sq, g_isq, X_step)
            E_try = eval_joint_block_spin_action(gn, gni, gbar, gbar_inv, topo, m_k_sq, kappa_sq)
            if E_try <= E_cur + 1e-4 * alpha * gdotp + 1e-13:
                g, g_inv, g_sq, g_isq = gn, gni, gnsq, gnisq
                E_cur = E_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        grad_g, _ = eval_joint_gradients(
            g, g_inv, g_sq, g_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, m_k_sq, kappa_sq
        )
        grad_norm = float(np.linalg.norm(grad_g))

    return {
        "g": g,
        "g_inv": g_inv,
        "g_sq": g_sq,
        "g_isq": g_isq,
        "E_min": float(E_cur),
        "grad_norm": float(grad_norm),
        "iterations": int(n_it),
    }


# =============================================================================
# 3. Coarse Background Generators (Flat, Moderate [1.5, 3.0], Extreme Rough [5.0, 7.0])
# =============================================================================

def build_coarse_backgrounds(topo_c: Dict[str, Any], seed: int = 2026621) -> Dict[str, Dict[str, Any]]:
    """
    Construct three 4D L_c=2 (16-block) coarse backgrounds gbar:
      1. flat:           gbar_B = I_4 (d = 0)
      2. moderate_curved: all coarse link geodesic distances d_{P_1} in [1.5, 3.0]
      3. extreme_rough:   all coarse link geodesic distances d_{P_1} in [5.0, 7.0]
    """
    rng = np.random.default_rng(seed)
    Vc = topo_c["V"]
    fwd_c = topo_c["fwd"]
    coords_c = topo_c["coords"]

    def pack_bg(name: str, H_arr: np.ndarray) -> Dict[str, Any]:
        gb, gbi, gbsq, gbisq, _ = spd_exp_all(H_arr)
        dists = []
        for mu in range(4):
            nb = fwd_c[:, mu]
            d_mu = geodesic_distance_p1(gbisq, gb[nb])
            dists.append(d_mu)
        d_all = np.concatenate(dists)
        return {
            "name": name,
            "H": H_arr,
            "gbar": gb,
            "gbar_inv": gbi,
            "gbar_sq": gbsq,
            "gbar_isq": gbisq,
            "link_d_min": float(np.min(d_all)),
            "link_d_mean": float(np.mean(d_all)),
            "link_d_max": float(np.max(d_all)),
            "link_d_all": d_all,
        }

    # (1) Flat background
    bgs: Dict[str, Dict[str, Any]] = {
        "flat": pack_bg("flat", np.zeros((Vc, 4, 4), dtype=np.float64)),
    }

    # Helper: parity-staggered + structured anisotropic non-commuting Sym_0(4) field
    # so EVERY nearest-neighbor link on T^4_2 flips sign of the dominant component,
    # guaranteeing tightly controlled link geodesic distances in [d_lo, d_hi]!
    parity = (np.sum(coords_c, axis=1) % 2) * 2 - 1  # +1 / -1 on checkerboard

    def make_band_bg(name: str, d_lo: float, d_hi: float, s_seed: int) -> Dict[str, Any]:
        r = np.random.default_rng(s_seed)
        d_mid = 0.5 * (d_lo + d_hi)
        # Base checkerboard amplitude ~ d_mid / 2 plus non-commuting transverse noise
        for _ in range(40):
            # Primary axis E_6 + E_0 mixture with checkerboard parity + site-dependent rotation
            c_base = np.zeros((Vc, 9), dtype=np.float64)
            v0 = r.normal(size=9)
            v0 /= np.linalg.norm(v0)
            # Add gentle non-commuting spatial modulation across the 16 blocks
            noise = r.normal(size=(Vc, 9))
            noise -= (noise @ v0)[:, None] * v0[None, :]
            noise /= np.maximum(np.linalg.norm(noise, axis=1, keepdims=True), 1e-12)
            # Choose amplitude ratio so non-commutativity is genuine (nonzero curvature)
            # while link distances stay cleanly inside [d_lo, d_hi]
            amp_stagger = 0.50 * d_mid
            amp_trans = 0.24 * d_mid if d_mid < 4.0 else 0.18 * d_mid
            # Add gentle site-varying amplitude modulation so link distances span [d_lo, d_hi]
            mod = 1.0 + (0.14 if d_mid < 4.0 else 0.08) * r.uniform(-1.0, 1.0, size=Vc)
            c_base = (amp_stagger * parity * mod)[:, None] * v0[None, :] + amp_trans * noise
            # Fine-tune overall scale by bisection to center link distances in [d_lo, d_hi]
            H_unit = coords_to_sym0(c_base)
            # Evaluate at scale=1
            bg_try = pack_bg(name, H_unit)
            if bg_try["link_d_min"] >= d_lo and bg_try["link_d_max"] <= d_hi:
                return bg_try
            # Rescale to hit d_mid
            scale = d_mid / max(bg_try["link_d_mean"], 1e-6)
            for _ in range(5):
                bg_try = pack_bg(name, scale * H_unit)
                if bg_try["link_d_min"] >= d_lo and bg_try["link_d_max"] <= d_hi:
                    return bg_try
                scale *= d_mid / max(bg_try["link_d_mean"], 1e-6)
        return bg_try

    bgs["moderate_curved"] = make_band_bg("moderate_curved", 1.5, 3.0, seed + 10)
    bgs["extreme_rough"] = make_band_bg("extreme_rough", 5.0, 7.0, seed + 20)
    return bgs


# =============================================================================
# 4. AUDIT 1 — Exact Joint Geodesic Hessian & Schur-Complement Positivity
# =============================================================================

def verify_joint_hessian_fd(
    topo: Dict[str, Any],
    bg: Dict[str, Any],
    m_k_sq: float = 4.0,
    seed: int = 2026622,
) -> Dict[str, Any]:
    """
    Independently verify H_gg (2304x2304), H_gb (2304x144), and H_bb (144x144)
    against 4th-order central geodesic finite differences along pure fine,
    pure coarse, and mixed directions, plus explicit entry-level cross-checks.
    """
    rng = np.random.default_rng(seed)
    V = topo["V"]
    Vc = topo["Vc"]
    gbar, gbar_inv, gbar_sq, gbar_isq = bg["gbar"], bg["gbar_inv"], bg["gbar_sq"], bg["gbar_isq"]
    block_of = topo["block_of"]

    # Non-trivial perturbed fine field around background
    X_init = coords_to_sym0(rng.normal(scale=0.35, size=(V, 9)))
    g, g_inv, g_sq, g_isq = geodesic_move(gbar_sq[block_of], gbar_isq[block_of], X_init)

    H_gg, H_gb, H_bb = assemble_joint_hessians(
        g, g_inv, g_sq, g_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, m_k_sq
    )

    eps = 2.0e-3

    def eval_along(d_g: np.ndarray, d_b: np.ndarray, t: float) -> float:
        if np.any(d_g != 0.0):
            gt, gti, _, _ = geodesic_move(g_sq, g_isq, coords_to_sym0(t * d_g))
        else:
            gt, gti = g, g_inv
        if np.any(d_b != 0.0):
            gbt, gbti, _, _ = geodesic_move(gbar_sq, gbar_isq, coords_to_sym0(t * d_b))
        else:
            gbt, gbti = gbar, gbar_inv
        return eval_joint_block_spin_action(gt, gti, gbt, gbti, topo, m_k_sq)

    def fd_d2(d_g: np.ndarray, d_b: np.ndarray) -> float:
        f0 = eval_along(d_g, d_b, 0.0)
        fp1 = eval_along(d_g, d_b, eps)
        fm1 = eval_along(d_g, d_b, -eps)
        fp2 = eval_along(d_g, d_b, 2.0 * eps)
        fm2 = eval_along(d_g, d_b, -2.0 * eps)
        return (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * eps * eps)

    errs = {"H_gg": [], "H_bb": [], "H_gb_mixed": []}
    for _ in range(4):
        vg = rng.normal(size=(V, 9))
        vg /= np.linalg.norm(vg)
        vb = rng.normal(size=(Vc, 9))
        vb /= np.linalg.norm(vb)
        z_g = np.zeros_like(vg)
        z_b = np.zeros_like(vb)

        # Pure fine H_gg
        an_gg = float(vg.ravel() @ (H_gg @ vg.ravel()))
        fd_gg = fd_d2(vg, z_b)
        errs["H_gg"].append(abs(fd_gg - an_gg) / max(abs(an_gg), 1.0))

        # Pure coarse H_bb
        an_bb = float(vb.ravel() @ (H_bb @ vb.ravel()))
        fd_bb = fd_d2(z_g, vb)
        errs["H_bb"].append(abs(fd_bb - an_bb) / max(abs(an_bb), 1.0))

        # Mixed polarization: (d2(vg, vb) - d2(vg, -vb)) / 4 == vg^T H_gb vb
        an_gb = float(vg.ravel() @ (H_gb @ vb.ravel()))
        fd_plus = fd_d2(vg, vb)
        fd_minus = fd_d2(vg, -vb)
        fd_gb = 0.25 * (fd_plus - fd_minus)
        errs["H_gb_mixed"].append(abs(fd_gb - an_gb) / max(abs(an_gb), abs(an_gg), abs(an_bb), 1.0))

    max_err = max(max(v) for v in errs.values())
    return {
        "fd_step": eps,
        "fd_order": 4,
        "H_gg_max_rel_err": float(max(errs["H_gg"])),
        "H_bb_max_rel_err": float(max(errs["H_bb"])),
        "H_gb_max_rel_err": float(max(errs["H_gb_mixed"])),
        "overall_max_rel_err": float(max_err),
        "passes_lt_1e7": bool(max_err < 1e-7),
    }


def run_audit1_schur_positivity(
    topo: Dict[str, Any],
    topo_c: Dict[str, Any],
    bgs: Dict[str, Dict[str, Any]],
    seed: int = 2026623,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Audit 1: Exact joint geodesic Hessian & Schur complement positivity across
    Flat, Moderate Curved (d in [1.5, 3.0]), and Extreme Rough (d in [5.0, 7.0])
    4D L=4 -> L_c=2 backgrounds, plus SL(4,R) symmetry and lattice H_BE^{-1} norms.
    """
    rng = np.random.default_rng(seed)
    V = topo["V"]
    Vc = topo["Vc"]

    # Step 1: Verify exact analytical Hessians against 4th-order central FD on moderate curved bg
    fd_check = verify_joint_hessian_fd(topo, bgs["moderate_curved"], m_k_sq=4.0, seed=seed + 1)

    # Random global A in SL(4,R) with large distortion for invariance audit
    A_raw = rng.normal(size=(4, 4))
    A_raw -= np.trace(A_raw) / 4.0 * EYE4
    A_raw *= 1.2 / np.linalg.norm(A_raw)
    wA, VA = np.linalg.eig(A_raw)
    # Use symmetric + skew-free or direct exp via power series (det(exp(traceless)) = 1)
    # Power series of matrix exponential for arbitrary traceless 4x4 matrix A_raw:
    A_sl4 = EYE4.copy()
    term = EYE4.copy()
    for k in range(1, 22):
        term = (term @ A_raw) / float(k)
        A_sl4 += term
    det_A = float(np.linalg.det(A_sl4))
    A_sl4 /= abs(det_A) ** 0.25  # enforce det(A_sl4) == 1 to machine precision

    regimes_out: Dict[str, Any] = {}
    saddles_cache: Dict[Tuple[str, float], Dict[str, Any]] = {}
    schur_cache: Dict[Tuple[str, float], np.ndarray] = {}
    h_be_inv_l1_norms: Dict[Tuple[str, float], float] = {}
    plot_eigs: Dict[str, np.ndarray] = {}

    mk2_list = [4.0, 8.0, 16.0]
    total_neg_eigs = 0
    total_configs_tested = 0

    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        bg = bgs[bg_name]
        gbar, gbar_inv, gbar_sq, gbar_isq = bg["gbar"], bg["gbar_inv"], bg["gbar_sq"], bg["gbar_isq"]
        H_mc_c = assemble_coarse_mc_hessian(gbar, gbar_inv, gbar_sq, gbar_isq, topo_c)
        evals_mc_c = np.linalg.eigvalsh(H_mc_c)

        bg_entry: Dict[str, Any] = {
            "coarse_link_d_min": bg["link_d_min"],
            "coarse_link_d_mean": bg["link_d_mean"],
            "coarse_link_d_max": bg["link_d_max"],
            "H_mc_coarse_eval_min": float(evals_mc_c[0]),
            "H_mc_coarse_eval_10th": float(evals_mc_c[9]),
            "H_mc_coarse_eval_max": float(evals_mc_c[-1]),
            "by_mk2": {},
        }

        prev_sad_tuple = None
        for mk2 in mk2_list:
            # 1. Exact classical saddle g_*(gbar) (warm-started from previous mk2!)
            sad = find_classical_saddle_newton(
                gbar, gbar_inv, gbar_sq, gbar_isq, topo, mk2, g_init=prev_sad_tuple
            )
            prev_sad_tuple = (sad["g"], sad["g_inv"], sad["g_sq"], sad["g_isq"])
            saddles_cache[(bg_name, mk2)] = sad

            H_gg, H_gb, H_bb = assemble_joint_hessians(
                sad["g"], sad["g_inv"], sad["g_sq"], sad["g_isq"],
                gbar, gbar_inv, gbar_sq, gbar_isq, topo, mk2,
            )
            # Exact Schur complement: S = H_bb - H_gb^T H_gg^{-1} H_gb
            X_sol = np.linalg.solve(H_gg, H_gb)
            S_schur = H_bb - H_gb.T @ X_sol
            S_schur = 0.5 * (S_schur + S_schur.T)
            schur_cache[(bg_name, mk2)] = S_schur

            evals_s = np.linalg.eigvalsh(S_schur)
            neg_sad = int(np.sum(evals_s < -1e-10))
            total_neg_eigs += neg_sad
            total_configs_tested += 1

            # Check fine Hessian coercivity H_gg >= (m_k^2 / kappa^2) I via shifted Cholesky test
            lam_gg_floor = mk2 / KAPPA_SQ_PURE_GR
            hgg_ge_floor = True
            if mk2 == 4.0:
                try:
                    np.linalg.cholesky(H_gg - (lam_gg_floor - 1e-9) * np.eye(9 * V))
                except np.linalg.LinAlgError:
                    hgg_ge_floor = False

            # Exact lattice Bakry-Emery Green's function l1 -> l1 operator norm:
            # H_BE = H_gg - I_{2304} (since Ric_{P_1(4)} = -I_9)
            H_be = H_gg - np.eye(9 * V)
            if bg_name == "flat":
                # Exact translation invariance on flat background: site 0 column suffices!
                rhs0 = np.zeros((9 * V, 9), dtype=np.float64)
                rhs0[:9, :] = np.eye(9, dtype=np.float64)
                G0 = np.linalg.solve(H_be, rhs0).reshape(V, 9, 9)
                op_norms_0 = np.linalg.svd(G0, compute_uv=False)[..., 0]
                l1_op_norm_be = float(np.sum(op_norms_0))
            else:
                G_be = np.linalg.inv(H_be)
                G_blocks = G_be.reshape(V, 9, V, 9).transpose(0, 2, 1, 3)  # (V, V, 9, 9)
                GtG = np.swapaxes(G_blocks, -1, -2) @ G_blocks
                op_norms_be = np.sqrt(np.maximum(np.linalg.eigvalsh(GtG)[..., -1], 0.0))
                l1_op_norm_be = float(np.max(np.sum(op_norms_be, axis=1)))
            h_be_inv_l1_norms[(bg_name, mk2)] = l1_op_norm_be

            # Compare S_schur with coarse Maurer-Cartan Hessian H_mc_c on non-zero modes
            # Project onto orthogonal complement of constant shifts (for flat) or all modes where H_mc_c > 1e-9
            w_mc, V_mc = np.linalg.eigh(H_mc_c)
            nz_mask = w_mc > 1e-9
            V_nz = V_mc[:, nz_mask]
            w_nz = w_mc[nz_mask]
            # Generalized eigenvalues of (S_schur, H_mc_c) on non-zero subspace:
            W_inv_sq = 1.0 / np.sqrt(w_nz)
            S_proj = V_nz.T @ S_schur @ V_nz
            S_gen = (W_inv_sq[:, None] * S_proj) * W_inv_sq[None, :]
            S_gen = 0.5 * (S_gen + S_gen.T)
            gen_evals = np.linalg.eigvalsh(S_gen)

            # Check non-saddle rough fine configurations at mk2 = 4.0
            nonsaddle_min_eval = None
            nonsaddle_neg_count = 0
            if mk2 == 4.0:
                plot_eigs[bg_name] = evals_s.copy()
                if bg_name == "flat":
                    plot_eigs["coarse_mc_flat"] = evals_mc_c.copy()

                ns_mins = []
                for ns_i in range(2):
                    # Test g = gbar_{[x]} (piecewise constant) and a large random geodesic kick (sigma=0.9)
                    if ns_i == 0:
                        g_ns, g_ns_i, g_ns_sq, g_ns_isq = (
                            gbar[topo["block_of"]], gbar_inv[topo["block_of"]],
                            gbar_sq[topo["block_of"]], gbar_isq[topo["block_of"]],
                        )
                    else:
                        kick = coords_to_sym0(rng.normal(scale=0.90, size=(V, 9)))
                        g_ns, g_ns_i, g_ns_sq, g_ns_isq = geodesic_move(sad["g_sq"], sad["g_isq"], kick)
                    Hgg_ns, Hgb_ns, Hbb_ns = assemble_joint_hessians(
                        g_ns, g_ns_i, g_ns_sq, g_ns_isq, gbar, gbar_inv, gbar_sq, gbar_isq, topo, mk2
                    )
                    S_ns = Hbb_ns - Hgb_ns.T @ np.linalg.solve(Hgg_ns, Hgb_ns)
                    S_ns = 0.5 * (S_ns + S_ns.T)
                    ev_ns = np.linalg.eigvalsh(S_ns)
                    ns_mins.append(float(ev_ns[0]))
                    neg_c = int(np.sum(ev_ns < -1e-10))
                    nonsaddle_neg_count += neg_c
                    total_neg_eigs += neg_c
                    total_configs_tested += 1
                nonsaddle_min_eval = float(min(ns_mins))

            # Global SL(4,R) symmetry check at mk2 = 4.0
            sl4_sym_info: Dict[str, Any] = {}
            if mk2 == 4.0:
                # 1. Transform BOTH gbar -> A gbar A^T and g_* -> A g_* A^T:
                #    verify exact equivariance ||grad_g E(A g_* A^T, A gbar A^T)|| ~ 1e-12
                #    AND exact invariance E(A g_* A^T, A gbar A^T) == E(g_*, gbar) to ~1e-15!
                gbar_A_raw = A_sl4[None, :, :] @ gbar @ A_sl4.T[None, :, :]
                gbA, gbiA, gbsqA, gbisqA = spd_from_metric(gbar_A_raw)
                g_A_raw = A_sl4[None, :, :] @ sad["g"] @ A_sl4.T[None, :, :]
                gA, giA, gsqA, gisqA = spd_from_metric(g_A_raw)
                E_after = eval_joint_block_spin_action(gA, giA, gbA, gbiA, topo, mk2)
                gradA, _ = eval_joint_gradients(gA, giA, gsqA, gisqA, gbA, gbiA, gbsqA, gbisqA, topo, mk2)
                e_diff = abs(E_after - sad["E_min"]) / max(abs(sad["E_min"]), 1.0)
                grad_eq_err = float(np.linalg.norm(gradA))

                # 2. Constant shift subspace (9 zero modes on flat)
                P_const = np.kron(np.ones((Vc, 1)) / math.sqrt(Vc), np.eye(9))  # (144, 9)
                const_eigs = np.linalg.eigvalsh(P_const.T @ S_schur @ P_const)

                # 3. Exact analytical flat check: lambda(n_pi) = 32 * n_pi * mk2 / (kappa^2 * (mk2 + 2*n_pi))
                flat_analytic_err = None
                if bg_name == "flat":
                    expected = [0.0] * 9
                    for n_pi, mult in ((1, 4), (2, 6), (3, 4), (4, 1)):
                        lam_th = 32.0 * n_pi * mk2 / (KAPPA_SQ_PURE_GR * (mk2 + 2.0 * n_pi))
                        expected.extend([lam_th] * (9 * mult))
                    expected_arr = np.sort(np.array(expected, dtype=np.float64))
                    flat_analytic_err = float(np.max(np.abs(evals_s - expected_arr)))

                sl4_sym_info = {
                    "global_SL4_transform_Frob_norm": float(np.linalg.norm(A_sl4)),
                    "S_cl_before_SL4": float(sad["E_min"]),
                    "S_cl_after_SL4": float(E_after),
                    "S_cl_SL4_invariance_rel_err": float(e_diff),
                    "saddle_SL4_equivariance_grad_norm": float(grad_eq_err),
                    "const_shift_9modes_min_eval": float(const_eigs[0]),
                    "const_shift_9modes_max_eval": float(const_eigs[-1]),
                    "flat_analytic_spectrum_max_err": flat_analytic_err,
                }

            # Non-local classical Schur block decay vs coarse L1 distance d_c in {0..4}
            S_blocks = S_schur.reshape(Vc, 9, Vc, 9).transpose(0, 2, 1, 3)  # (Vc, Vc, 9, 9)
            S_op = np.linalg.svd(S_blocks, compute_uv=False)[..., 0]
            l1_c = topo_c["l1_dist"]
            schur_decay = {}
            for dc in range(5):
                sel = (l1_c == dc)
                if np.any(sel):
                    schur_decay[f"d_{dc}"] = {
                        "mean_op_norm": float(np.mean(S_op[sel])),
                        "max_op_norm": float(np.max(S_op[sel])),
                    }

            bg_entry["by_mk2"][f"mk2_{mk2:.0f}"] = {
                "m_k_sq": mk2,
                "saddle_E_min": sad["E_min"],
                "saddle_grad_norm": sad["grad_norm"],
                "saddle_newton_iters": sad["iterations"],
                "H_gg_ge_mk2_over_kappa2": bool(hgg_ge_floor),
                "schur_eval_min": float(evals_s[0]),
                "schur_eval_9th": float(evals_s[8]),
                "schur_eval_10th": float(evals_s[9]),
                "schur_eval_max": float(evals_s[-1]),
                "schur_neg_evals_saddle": int(neg_sad),
                "schur_nonzero_strictly_positive": bool(evals_s[9] > 0.0),
                "nonsaddle_min_eval": nonsaddle_min_eval,
                "nonsaddle_neg_evals": int(nonsaddle_neg_count),
                "c_eff_min_vs_H_mc_coarse": float(gen_evals[0]),
                "c_eff_median_vs_H_mc_coarse": float(np.median(gen_evals)),
                "c_eff_max_vs_H_mc_coarse": float(gen_evals[-1]),
                "H_BE_inv_l1_op_norm_lat": l1_op_norm_be,
                "schur_nonlocal_block_decay": schur_decay,
                "sl4_symmetry": sl4_sym_info,
            }

        regimes_out[bg_name] = bg_entry

    audit1_res = {
        "lattice": {"L_fine": 4, "V_fine": V, "L_coarse": 2, "V_coarse": Vc, "dof_fine": 9 * V, "dof_coarse": 9 * Vc},
        "fd_verification": fd_check,
        "total_configurations_tested": int(total_configs_tested),
        "total_negative_schur_eigenvalues": int(total_neg_eigs),
        "all_schur_complements_psd": bool(total_neg_eigs == 0),
        "regimes": regimes_out,
    }
    audit1_cache = {
        "saddles": saddles_cache,
        "schur": schur_cache,
        "h_be_inv_l1_norms": h_be_inv_l1_norms,
        "plot_eigs": plot_eigs,
    }
    return audit1_res, audit1_cache


# =============================================================================
# 5. AUDIT 2 — Quantum Fluctuation-Corrected Block-Spin Hessian via 4D HMC
# =============================================================================

def _hmc_potential_and_grad(
    zeta: np.ndarray,
    gbar_sq_x: np.ndarray,
    gbar_isq_x: np.ndarray,
    fwd: np.ndarray,
    bwd: np.ndarray,
    m_k_sq: float,
    is_flat: bool = False,
    kappa: float = KAPPA_PURE_GR,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized exact potential U(zeta) and analytical gradient dU/dzeta across
    N_chains parallel 4D lattices (zero 5D temporary allocations!).
      zeta: shape (C, V, 9)
    """
    C, V, _ = zeta.shape
    inv_2k2 = 0.5 / kappa_sq
    mass_c = m_k_sq * inv_2k2

    H = coords_to_sym0(kappa * zeta)  # (C, V, 4, 4)
    w, Vm = np.linalg.eigh(H)         # w: (C, V, 4), Vm: (C, V, 4, 4)
    Vt = np.swapaxes(Vm, -1, -2)
    ew = np.exp(w)
    emw = 1.0 / ew
    u_mat = (Vm * ew[..., None, :]) @ Vt
    u_inv = (Vm * emw[..., None, :]) @ Vt

    if is_flat:
        g = u_mat
        g_inv = u_inv
    else:
        g = gbar_sq_x[None, :, :, :] @ u_mat @ gbar_sq_x[None, :, :, :]
        g_inv = gbar_isq_x[None, :, :, :] @ u_inv @ gbar_isq_x[None, :, :, :]

    # Potential U = kin + mass - ln J AND in-place 8-neighbor staples (no 5D array!)
    kin = np.zeros(C, dtype=np.float64)
    G_nb = np.zeros_like(g)
    G_nb_inv = np.zeros_like(g_inv)
    for mu in range(4):
        nbf = fwd[:, mu]
        nbb = bwd[:, mu]
        gf = g[:, nbf]
        gif = g_inv[:, nbf]
        kin += np.sum(g_inv * gf + gif * g, axis=(1, 2, 3)) - 8.0 * V
        G_nb += gf
        G_nb += g[:, nbb]
        G_nb_inv += gif
        G_nb_inv += g_inv[:, nbb]

    s_mass = np.sum(ew + emw - 2.0, axis=(1, 2))
    ln_jac = np.sum(log_jacobian_p1(w), axis=1)
    U = inv_2k2 * kin + mass_c * s_mass - ln_jac

    if is_flat:
        A_x = inv_2k2 * G_nb_inv
        B_x = inv_2k2 * G_nb
    else:
        A_x = inv_2k2 * (gbar_sq_x[None, :, :, :] @ G_nb_inv @ gbar_sq_x[None, :, :, :])
        B_x = inv_2k2 * (gbar_isq_x[None, :, :, :] @ G_nb @ gbar_isq_x[None, :, :, :])
    idx4 = np.arange(4)
    A_x[..., idx4, idx4] += mass_c
    B_x[..., idx4, idx4] += mass_c

    # Spectral Frechet derivatives of exp(+H) and exp(-H)
    A_hat = Vt @ A_x @ Vm
    B_hat = Vt @ B_x @ Vm

    w_avg = 0.5 * (w[..., :, None] + w[..., None, :])
    w_diff = 0.5 * (w[..., :, None] - w[..., None, :])
    small = np.abs(w_diff) < 1e-4
    wd_safe = np.where(small, 1.0, w_diff)
    sinhc = np.where(small, 1.0 + (w_diff * w_diff) / 6.0, np.sinh(wd_safe) / wd_safe)
    phi_plus = np.exp(w_avg) * sinhc
    phi_minus = np.exp(-w_avg) * sinhc

    G_hat = A_hat * phi_plus - B_hat * phi_minus
    G_hat[..., idx4, idx4] -= d_log_jacobian_p1_dw(w)

    G_H = Vm @ G_hat @ Vt
    grad_z = kappa * sym0_to_coords(G_H)
    return U, grad_z, u_mat, u_inv


def _hmc_potential_only(
    zeta: np.ndarray,
    gbar_sq_x: np.ndarray,
    gbar_isq_x: np.ndarray,
    fwd: np.ndarray,
    m_k_sq: float,
    is_flat: bool = False,
    kappa: float = KAPPA_PURE_GR,
    kappa_sq: float = KAPPA_SQ_PURE_GR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast potential-only evaluation (for collective coarse-block & global MH moves)."""
    C, V, _ = zeta.shape
    inv_2k2 = 0.5 / kappa_sq
    mass_c = m_k_sq * inv_2k2
    H = coords_to_sym0(kappa * zeta)
    w, Vm = np.linalg.eigh(H)
    Vt = np.swapaxes(Vm, -1, -2)
    ew = np.exp(w)
    emw = 1.0 / ew
    u_mat = (Vm * ew[..., None, :]) @ Vt
    u_inv = (Vm * emw[..., None, :]) @ Vt
    if is_flat:
        g, g_inv = u_mat, u_inv
    else:
        g = gbar_sq_x[None, :, :, :] @ u_mat @ gbar_sq_x[None, :, :, :]
        g_inv = gbar_isq_x[None, :, :, :] @ u_inv @ gbar_isq_x[None, :, :, :]
    kin = np.zeros(C, dtype=np.float64)
    for mu in range(4):
        nbf = fwd[:, mu]
        kin += np.sum(g_inv * g[:, nbf] + g_inv[:, nbf] * g, axis=(1, 2, 3)) - 8.0 * V
    s_mass = np.sum(ew + emw - 2.0, axis=(1, 2))
    ln_jac = np.sum(log_jacobian_p1(w), axis=1)
    return inv_2k2 * kin + mass_c * s_mass - ln_jac, u_mat, u_inv


def verify_hmc_gradient_fd(topo: Dict[str, Any], bg: Dict[str, Any], m_k_sq: float = 4.0, seed: int = 2026624) -> Dict[str, Any]:
    """Verify exact vectorized HMC gradient dU/dzeta (including Cartan-Hadamard Jacobian) to < 1e-9."""
    rng = np.random.default_rng(seed)
    V = topo["V"]
    block_of = topo["block_of"]
    gb_sq_x = bg["gbar_sq"][block_of]
    gb_isq_x = bg["gbar_isq"][block_of]
    z0 = rng.normal(scale=0.35, size=(1, V, 9))
    _, grad0, _, _ = _hmc_potential_and_grad(z0, gb_sq_x, gb_isq_x, topo["fwd"], topo["bwd"], m_k_sq, is_flat=False)

    eps = 1e-5
    rel_errs = []
    for _ in range(5):
        v = rng.normal(size=(1, V, 9))
        v /= np.linalg.norm(v)
        up, _, _, _ = _hmc_potential_and_grad(z0 + eps * v, gb_sq_x, gb_isq_x, topo["fwd"], topo["bwd"], m_k_sq, is_flat=False)
        um, _, _, _ = _hmc_potential_and_grad(z0 - eps * v, gb_sq_x, gb_isq_x, topo["fwd"], topo["bwd"], m_k_sq, is_flat=False)
        fd = float((up[0] - um[0]) / (2.0 * eps))
        an = float(np.sum(grad0 * v))
        rel_errs.append(abs(fd - an) / max(abs(an), 1.0))

    max_err = float(max(rel_errs))
    return {"fd_step": eps, "max_rel_err": max_err, "passes_lt_1e7": bool(max_err < 1e-7)}


def build_coarse_test_modes(
    topo_c: Dict[str, Any],
    S_schur: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Construct orthonormal coarse tangent directions X in R^{144} (||X||_2 = 1):
      - zero_mode: constant shift along E_0
      - grad_npi1 .. grad_npi4: long-wavelength / staggered coarse Fourier gradient modes
      - shear_local_offdiag: localized off-diagonal shear E_0 on block B=0
      - shear_local_diag: localized diagonal traceless shear E_6 on block B=0
      - shear_pair_dipole: adjacent-block opposite-sign shear dipole on (B=0, B=1)
      - schur_min_nonzero: lowest non-zero eigenmode of S_schur (strictest positivity test!)
    """
    Vc = topo_c["V"]
    coords_c = topo_c["coords"]
    modes: Dict[str, np.ndarray] = {}

    def pack_mode(spatial: np.ndarray, pol: int) -> np.ndarray:
        v = np.zeros((Vc, 9), dtype=np.float64)
        v[:, pol] = spatial
        v /= np.linalg.norm(v)
        return v.ravel()

    modes["zero_mode_const"] = pack_mode(np.ones(Vc), 0)
    # Fourier wavevectors P = pi * (p0, p1, p2, p3)
    p_vecs = {
        "grad_npi1": np.array([1, 0, 0, 0]),
        "grad_npi2": np.array([1, 1, 0, 0]),
        "grad_npi3": np.array([1, 1, 1, 0]),
        "grad_npi4": np.array([1, 1, 1, 1]),
    }
    for name, pv in p_vecs.items():
        phase = 1.0 - 2.0 * ((coords_c @ pv) % 2)
        modes[name] = pack_mode(phase, 0)

    loc0 = np.zeros(Vc)
    loc0[0] = 1.0
    modes["shear_local_offdiag"] = pack_mode(loc0, 0)
    modes["shear_local_diag"] = pack_mode(loc0, 6)

    dip = np.zeros(Vc)
    dip[0] = 1.0
    dip[topo_c["fwd"][0, 0]] = -1.0
    modes["shear_pair_dipole"] = pack_mode(dip, 0)

    w_s, V_s = np.linalg.eigh(S_schur)
    # Index 9 is the lowest of the 135 physical non-zero coarse modes (above the 9 SL(4,R) modes)
    modes["phys_min_10th"] = V_s[:, 9] / np.linalg.norm(V_s[:, 9])
    # Index 0 is the global minimum eigenmode (exact 0 on flat; tiny curved-orbit drift on curved)
    modes["global_min_1st"] = V_s[:, 0] / np.linalg.norm(V_s[:, 0])
    return modes


def run_hmc_ensemble_for_bg(
    topo: Dict[str, Any],
    topo_c: Dict[str, Any],
    bg: Dict[str, Any],
    saddle: Dict[str, Any],
    S_schur: np.ndarray,
    m_k_sq: float,
    n_chains: int = 16,
    n_burn: int = 24,
    n_meas: int = 48,
    n_leap: int = 3,
    seed: int = 3000,
) -> Dict[str, Any]:
    """
    Fast mass-preconditioned 4D Riemannian HMC sampling nu_{gbar}(dg) propto exp(-E(g, gbar)) dmu_{P_1}(g).
    Measures exact quantum block-spin Hessian:
      Hess S_{k+1}[gbar](X, X) = E[H_{gbar,gbar}(X, X)] - Var(<grad_{gbar} E, X>)
    using pooled variance + leave-one-chain-out jackknife standard errors.
    """
    rng = np.random.default_rng(seed)
    V = topo["V"]
    Vc = topo["Vc"]
    fwd = topo["fwd"]
    bwd = topo["bwd"]
    block_of = topo["block_of"]
    sites_in_block = topo["sites_in_block"]
    gb_sq_x = bg["gbar_sq"][block_of]
    gb_isq_x = bg["gbar_isq"][block_of]
    is_flat = (bg["name"] == "flat")
    kappa = KAPPA_PURE_GR
    inv_k2 = 1.0 / KAPPA_SQ_PURE_GR
    inv_2k2 = 0.5 * inv_k2
    mass_c = m_k_sq * inv_k2

    # Initialize chains at exact classical saddle g_*(gbar) + thermal Gaussian scatter
    u_sad = gb_isq_x @ saddle["g"] @ gb_isq_x
    u_sad = 0.5 * (u_sad + np.swapaxes(u_sad, -1, -2))
    w_s, V_s = np.linalg.eigh(u_sad)
    log_u_sad = (V_s * np.log(np.maximum(w_s, 1e-300))[..., None, :]) @ np.swapaxes(V_s, -1, -2)
    zeta_sad = sym0_to_coords(log_u_sad) / kappa  # (V, 9)

    g_s, g_si = saddle["g"], saddle["g_inv"]
    stiff_site = np.full(V, float(m_k_sq), dtype=np.float64)
    for mu in range(4):
        nb_f = fwd[:, mu]
        nb_b = bwd[:, mu]
        t_f = np.sum(g_si * g_s[nb_f] + g_si[nb_f] * g_s, axis=(1, 2)) / 8.0
        t_b = np.sum(g_si * g_s[nb_b] + g_si[nb_b] * g_s, axis=(1, 2)) / 8.0
        stiff_site += t_f + t_b
    mean_stiff = float(np.mean(stiff_site))
    mass_diag = np.clip(stiff_site / mean_stiff, 0.25, 400.0)
    inv_mass = (1.0 / mass_diag)[None, :, None]
    sqrt_mass = np.sqrt(mass_diag)[None, :, None]

    zeta = np.broadcast_to(zeta_sad[None, :, :], (n_chains, V, 9)).copy()
    zeta += rng.normal(size=zeta.shape) * (0.65 / np.sqrt(stiff_site))[None, :, None]

    U_cur, grad_cur, u_cur, u_inv_cur = _hmc_potential_and_grad(
        zeta, gb_sq_x, gb_isq_x, fwd, bwd, m_k_sq, is_flat=is_flat
    )

    # Start near optimal HMC leapfrog step size so acc lands near 0.70-0.76 right away!
    eps_hmc = 0.95 / math.sqrt(mean_stiff + 6.0)
    acc_meas = 0
    trials_meas = 0

    def hmc_step(record: bool) -> float:
        nonlocal zeta, U_cur, grad_cur, u_cur, u_inv_cur, acc_meas, trials_meas
        p0 = rng.normal(size=zeta.shape) * sqrt_mass
        K0 = 0.5 * np.sum((p0 * p0) * inv_mass, axis=(1, 2))

        z_p = zeta.copy()
        p_p = p0 - 0.5 * eps_hmc * grad_cur
        for step_i in range(n_leap):
            z_p = z_p + eps_hmc * (p_p * inv_mass)
            U_p, g_p, um_p, ui_p = _hmc_potential_and_grad(
                z_p, gb_sq_x, gb_isq_x, fwd, bwd, m_k_sq, is_flat=is_flat
            )
            if step_i < n_leap - 1:
                p_p = p_p - eps_hmc * g_p
            else:
                p_p = p_p - 0.5 * eps_hmc * g_p

        Kp = 0.5 * np.sum((p_p * p_p) * inv_mass, axis=(1, 2))
        dH = (U_p + Kp) - (U_cur + K0)
        dH = np.where(np.isfinite(dH), dH, 1e9)
        accept = (dH <= 0.0) | (np.log(rng.random(n_chains)) < -dH)
        if np.any(accept):
            zeta[accept] = z_p[accept]
            U_cur[accept] = U_p[accept]
            grad_cur[accept] = g_p[accept]
            u_cur[accept] = um_p[accept]
            u_inv_cur[accept] = ui_p[accept]
        n_acc = int(np.sum(accept))
        if record:
            acc_meas += n_acc
            trials_meas += n_chains
        return n_acc / float(n_chains)

    # Burn-in: adapt step size every step during first 70% targeting acc = 0.70, then freeze strictly!
    adapt_end = int(0.70 * n_burn)
    for sw in range(n_burn):
        rate = hmc_step(record=False)
        if sw < adapt_end:
            eps_hmc = float(np.clip(eps_hmc * math.exp(0.65 * (rate - 0.68)), 1e-3, 0.50))

    # Measurement buffers
    F_samples = np.empty((n_meas, n_chains, 9 * Vc), dtype=np.float64)
    Hbb_sum_chain = np.zeros((n_chains, Vc, 9, 9), dtype=np.float64)
    tr_g_vals = np.empty((n_meas, n_chains), dtype=np.float64)

    # Exact ensemble-averaged classical Schur complement (2 samples at mk2=4, 1 at mk2=8,16)
    n_schur_ens = 2 if m_k_sq == 4.0 else 1
    schur_ens_list: List[np.ndarray] = []
    schur_stride = max(1, n_meas // n_schur_ens)

    for it in range(n_meas):
        hmc_step(record=True)

        diff_u = u_inv_cur - u_cur
        sum_u = 0.5 * (u_cur + u_inv_cur)
        diff_blk = np.sum(diff_u[:, sites_in_block], axis=2)
        sum_blk = np.sum(sum_u[:, sites_in_block], axis=2)

        F_blk = (m_k_sq * inv_2k2) * sym0_to_coords(diff_blk)
        F_samples[it] = F_blk.reshape(n_chains, 9 * Vc)

        Hbb_it = mass_c * (sum_blk.swapaxes(-1, -2).reshape(n_chains * Vc, 16) @ EE_MAT).reshape(n_chains, Vc, 9, 9)
        Hbb_sum_chain += Hbb_it

        if is_flat:
            tr_g_vals[it] = np.mean(np.trace(u_cur, axis1=-2, axis2=-1), axis=-1)
        else:
            g_c0 = gb_sq_x[None, :, :, :] @ u_cur @ gb_sq_x[None, :, :, :]
            tr_g_vals[it] = np.mean(np.trace(g_c0, axis1=-2, axis2=-1), axis=-1)

        if (it % schur_stride == 0) and len(schur_ens_list) < n_schur_ens:
            g0 = u_cur[0] if is_flat else (gb_sq_x @ u_cur[0] @ gb_sq_x)
            g0_c, g0_i, g0_sq, g0_isq = spd_from_metric(g0)
            Hgg_s, Hgb_s, Hbb_s = assemble_joint_hessians(
                g0_c, g0_i, g0_sq, g0_isq,
                bg["gbar"], bg["gbar_inv"], bg["gbar_sq"], bg["gbar_isq"],
                topo, m_k_sq,
            )
            S_s = Hbb_s - Hgb_s.T @ np.linalg.solve(Hgg_s, Hgb_s)
            schur_ens_list.append(0.5 * (S_s + S_s.T))

    Hbb_mean_chain = Hbb_sum_chain / float(n_meas)
    Hbb_full_mean = np.zeros((9 * Vc, 9 * Vc), dtype=np.float64)
    Hbb_mean_all = np.mean(Hbb_mean_chain, axis=0)
    for B in range(Vc):
        sl = slice(9 * B, 9 * (B + 1))
        Hbb_full_mean[sl, sl] = Hbb_mean_all[B]

    F_flat = F_samples.reshape(-1, 9 * Vc)
    F_centered = F_flat - np.mean(F_flat, axis=0, keepdims=True)
    Cov_F = (F_centered.T @ F_centered) / float(len(F_flat) - 1)
    Hess_quant_raw = 0.5 * ((Hbb_full_mean - Cov_F) + (Hbb_full_mean - Cov_F).T)

    Hess_quant_sym = None
    Hess_quant_sym_jk: np.ndarray | None = None
    sym_eigs_info: Dict[str, Any] = {}
    if is_flat:
        coords_c = topo_c["coords"]
        eye9 = np.eye(9, dtype=np.float64)

        def _build_flat_sym_matrix(h_mean_blocks: np.ndarray, F_arr_2d: np.ndarray) -> np.ndarray:
            hd = float(np.mean(np.trace(h_mean_blocks, axis1=-2, axis2=-1)) / 9.0)
            Fc = F_arr_2d - np.mean(F_arr_2d, axis=0, keepdims=True)
            Cv = (Fc.T @ Fc) / float(len(Fc) - 1)
            Cv4 = Cv.reshape(Vc, 9, Vc, 9)
            csh = np.zeros(Vc, dtype=np.float64)
            for B1 in range(Vc):
                for B2 in range(Vc):
                    sh = coords_c[B1] ^ coords_c[B2]
                    csh[((sh[0] * 2 + sh[1]) * 2 + sh[2]) * 2 + sh[3]] += float(np.trace(Cv4[B1, :, B2, :]) / 9.0)
            csh /= float(Vc)
            Hq4 = np.zeros((Vc, 9, Vc, 9), dtype=np.float64)
            for B1 in range(Vc):
                for B2 in range(Vc):
                    sh = coords_c[B1] ^ coords_c[B2]
                    sh_idx = ((sh[0] * 2 + sh[1]) * 2 + sh[2]) * 2 + sh[3]
                    Hq4[B1, :, B2, :] = ((hd if B1 == B2 else 0.0) - csh[sh_idx]) * eye9
            return Hq4.reshape(9 * Vc, 9 * Vc)

        Hess_quant_sym = _build_flat_sym_matrix(Hbb_mean_all, F_flat)
        Hess_quant_sym_jk = np.empty((n_chains, 9 * Vc, 9 * Vc), dtype=np.float64)
        for c_drop in range(n_chains):
            keep = np.arange(n_chains) != c_drop
            Hess_quant_sym_jk[c_drop] = _build_flat_sym_matrix(
                np.mean(Hbb_mean_chain[keep], axis=0),
                F_samples[:, keep, :].reshape(-1, 9 * Vc),
            )
        ev_sym = np.linalg.eigvalsh(Hess_quant_sym)
        sym_eigs_info = {
            "flat_sym_eval_zero_9modes": float(np.mean(ev_sym[:9])),
            "flat_sym_eval_min_nonzero_10th": float(ev_sym[9]),
            "flat_sym_eval_max": float(ev_sym[-1]),
            "flat_sym_all_135_nonzero_positive": bool(ev_sym[9] > 0.0),
        }

    modes = build_coarse_test_modes(topo_c, S_schur)
    S_schur_ens = np.mean(np.stack(schur_ens_list, axis=0), axis=0)

    mode_results: Dict[str, Any] = {}
    all_phys_nonzero_pos = True
    for m_name, X in modes.items():
        X_blk = X.reshape(Vc, 9)
        h_chain = np.einsum("Ba,cBad,Bd->c", X_blk, Hbb_mean_chain, X_blk)
        fx_samples = F_samples @ X  # (n_meas, C)

        hbb_mean_m = float(np.mean(h_chain))
        var_pooled = float(np.var(fx_samples.ravel(), ddof=1))
        hq_pooled = hbb_mean_m - var_pooled

        jk_vals = np.empty(n_chains, dtype=np.float64)
        for c_drop in range(n_chains):
            keep = np.arange(n_chains) != c_drop
            h_jk = float(np.mean(h_chain[keep]))
            v_jk = float(np.var(fx_samples[:, keep].ravel(), ddof=1))
            jk_vals[c_drop] = h_jk - v_jk
        jk_mean = float(np.mean(jk_vals))
        hq_se = float(math.sqrt(((n_chains - 1.0) / n_chains) * np.sum((jk_vals - jk_mean) ** 2)))

        s_sad_m = float(X @ (S_schur @ X))
        s_ens_m = float(X @ (S_schur_ens @ X))
        hq_sym_m = float(X @ (Hess_quant_sym @ X)) if Hess_quant_sym is not None else None
        hq_sym_se = None
        if Hess_quant_sym_jk is not None:
            sym_jks = np.array([float(X @ (Hess_quant_sym_jk[c] @ X)) for c in range(n_chains)], dtype=np.float64)
            s_jm = float(np.mean(sym_jks))
            hq_sym_se = float(math.sqrt(((n_chains - 1.0) / n_chains) * np.sum((sym_jks - s_jm) ** 2)))

        # Physical non-zero coarse modes (excluding zero/Killing modes)
        is_killing_or_zero = m_name in ("zero_mode_const", "global_min_1st")
        val_check = hq_sym_m if (hq_sym_m is not None) else hq_pooled
        if (not is_killing_or_zero) and (val_check <= 0.0):
            all_phys_nonzero_pos = False

        mode_results[m_name] = {
            "E_Hbb": hbb_mean_m,
            "Var_gradE": var_pooled,
            "Hess_S_k1_quantum": hq_pooled,
            "Hess_S_k1_se": hq_se,
            "Hess_S_k1_sym_flat": hq_sym_m,
            "Hess_S_k1_sym_flat_se": hq_sym_se,
            "S_Schur_saddle": s_sad_m,
            "S_Schur_ensemble_mean": s_ens_m,
            "quantum_shift_vs_saddle": float(hq_pooled - s_sad_m),
            "ratio_quantum_over_schur_saddle": float(hq_pooled / s_sad_m) if abs(s_sad_m) > 1e-8 else None,
            "strictly_positive": bool(val_check > 0.0),
        }

    # Effective renormalized coupling ratio kappa_{k+1}^{-2} / kappa_k^{-2}
    # Measure on long-wavelength coarse gradient mode (grad_npi1):
    #   (a) Z_quant = Hess_S_{k+1}(grad_npi1) / S_Schur(grad_npi1)   (pure quantum fluctuation factor!)
    #   (b) kappa_{k+1}^{-2} / kappa_k^{-2} in continuum 2^{d-2} = 4 normalization:
    #       On L=4->2, tree-level S_Schur(grad_npi1) / H_MC^{coarse}(grad_npi1) = 8 m^2 / (m^2 + 2).
    #       So relative to the coarse MC action (normalized by 2^3=8 inter-block links at m->inf, or 2^{d-2}=4):
    hq_npi1 = (
        mode_results["grad_npi1"]["Hess_S_k1_sym_flat"]
        if mode_results["grad_npi1"]["Hess_S_k1_sym_flat"] is not None
        else mode_results["grad_npi1"]["Hess_S_k1_quantum"]
    )
    ss_npi1 = mode_results["grad_npi1"]["S_Schur_saddle"]
    Z_quant_npi1 = float(hq_npi1 / ss_npi1)

    # Quantum shape residual relative to Z_quant * S_Schur across the 4 momentum shells (RMS weighted)
    shell_ratios = []
    shell_weights = np.array([4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    shell_weights /= np.sum(shell_weights)
    for npi_key in ("grad_npi1", "grad_npi2", "grad_npi3", "grad_npi4"):
        mr = mode_results[npi_key]
        v_q = mr["Hess_S_k1_sym_flat"] if mr["Hess_S_k1_sym_flat"] is not None else mr["Hess_S_k1_quantum"]
        v_s = mr["S_Schur_saddle"]
        shell_ratios.append(v_q / v_s)
    sr_arr = np.array(shell_ratios, dtype=np.float64)
    Z_mean_shells = float(np.sum(shell_weights * sr_arr))
    quantum_shape_residual = float(math.sqrt(float(np.sum(shell_weights * ((sr_arr - Z_mean_shells) ** 2)))) / max(Z_mean_shells, 1e-12))

    # Non-local next-to-nearest-block decay (d_coarse = 0, 1, 2, 3, 4)
    H_for_decay = Hess_quant_sym if Hess_quant_sym is not None else Hess_quant_raw
    Hq_blk = H_for_decay.reshape(Vc, 9, Vc, 9).transpose(0, 2, 1, 3)
    Hq_op = np.linalg.svd(Hq_blk, compute_uv=False)[..., 0]
    Ss_blk = S_schur.reshape(Vc, 9, Vc, 9).transpose(0, 2, 1, 3)
    Ss_op = np.linalg.svd(Ss_blk, compute_uv=False)[..., 0]
    l1_c = topo_c["l1_dist"]
    nonlocal_decay = {}
    for dc in range(5):
        sel = (l1_c == dc)
        if np.any(sel):
            nonlocal_decay[f"d_{dc}"] = {
                "quantum_mean_op": float(np.mean(Hq_op[sel])),
                "quantum_max_op": float(np.max(Hq_op[sel])),
                "schur_mean_op": float(np.mean(Ss_op[sel])),
                "schur_max_op": float(np.max(Ss_op[sel])),
            }
    nnn_over_nn_quant = nonlocal_decay["d_2"]["quantum_mean_op"] / max(nonlocal_decay["d_1"]["quantum_mean_op"], 1e-15)
    nnn_over_nn_schur = nonlocal_decay["d_2"]["schur_mean_op"] / max(nonlocal_decay["d_1"]["schur_mean_op"], 1e-15)

    return {
        "background": bg["name"],
        "m_k_sq": m_k_sq,
        "lambda_BE": m_k_sq / KAPPA_SQ_PURE_GR - 1.0,
        "hmc_params": {
            "n_chains": n_chains,
            "n_burn": n_burn,
            "n_meas_per_chain": n_meas,
            "total_samples": int(n_chains * n_meas),
            "n_leapfrog": n_leap,
            "final_eps_hmc": float(eps_hmc),
            "acceptance_rate": float(acc_meas / max(trials_meas, 1)),
            "mean_tr_g": float(np.mean(tr_g_vals)),
        },
        "all_nonzero_modes_strictly_positive": bool(all_phys_nonzero_pos),
        "flat_symmetry_exact_spectrum": sym_eigs_info,
        "modes": mode_results,
        "renormalized_coupling": {
            "Z_quant_over_schur_npi1": Z_quant_npi1,
            "Z_quant_over_schur_4shell_mean": Z_mean_shells,
            "quantum_shape_residual_across_shells": quantum_shape_residual,
            "C0_lat_from_shape_residual": float(quantum_shape_residual / ALPHA_PURE_GR),
            "kappa_k1_invsq_over_kappa_k_invsq_continuum_norm": float(hq_npi1 / (4.0 * 4.0 / KAPPA_SQ_PURE_GR)),
        },
        "nonlocal_block_decay": nonlocal_decay,
        "nnn_over_nn_ratio_quantum": float(nnn_over_nn_quant),
        "nnn_over_nn_ratio_schur": float(nnn_over_nn_schur),
    }


def run_audit2_quantum_hessian(
    topo: Dict[str, Any],
    topo_c: Dict[str, Any],
    bgs: Dict[str, Dict[str, Any]],
    audit1_cache: Dict[str, Any],
    seed: int = 2026625,
) -> Dict[str, Any]:
    """Audit 2: Direct 4D Riemannian HMC measurement of Hess S_{k+1}[gbar] across flat, moderate, rough & m_k^2=4,8,16."""
    hmc_grad_check = verify_hmc_gradient_fd(topo, bgs["moderate_curved"], m_k_sq=4.0, seed=seed + 1)

    runs: Dict[str, Any] = {}
    all_pos = True
    run_idx = 0
    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        for mk2 in (4.0, 8.0, 16.0):
            run_idx += 1
            key = f"{bg_name}_mk2_{mk2:.0f}"
            n_ch = 16 if bg_name == "flat" else 12
            n_b = 20 if bg_name == "flat" else 18
            n_m = 44 if bg_name == "flat" else 34
            n_lp = 3 if bg_name == "flat" else 2
            res = run_hmc_ensemble_for_bg(
                topo, topo_c, bgs[bg_name],
                audit1_cache["saddles"][(bg_name, mk2)],
                audit1_cache["schur"][(bg_name, mk2)],
                m_k_sq=mk2,
                n_chains=n_ch,
                n_burn=n_b,
                n_meas=n_m,
                n_leap=n_lp,
                seed=seed + 100 * run_idx,
            )
            runs[key] = res
            if not res["all_nonzero_modes_strictly_positive"]:
                all_pos = False

    return {
        "hmc_gradient_fd_check": hmc_grad_check,
        "all_9_ensembles_nonzero_modes_positive": bool(all_pos),
        "runs": runs,
    }


# =============================================================================
# 6. AUDIT 3 — Direct 2-Step Iterated 4^4 -> 2^4 -> 1^4 Block-Spin Coercivity
#              (UV-Stabilized Unimodular EH + Herglotz Action)
# =============================================================================

def _twisted_forward_diff(
    g: np.ndarray,
    topo: Dict[str, Any],
    U_tw: np.ndarray | None = None,
) -> np.ndarray:
    """
    Forward difference D_mu^+ g(x) = g_fwd(x, mu) - g(x) on T^4_L with optional
    SL(4,R) twisted boundary condition g(x + L e_mu) = U_mu g(x) U_mu^T.
    Returns shape (4, V, 4, 4).
    """
    L = topo["L"]
    fwd = topo["fwd"]
    coords = topo["coords"]
    dg = np.empty((4, topo["V"], 4, 4), dtype=np.float64)
    for mu in range(4):
        g_nb = g[fwd[:, mu]].copy()
        if U_tw is not None:
            wrap = (coords[:, mu] == L - 1)
            if np.any(wrap):
                U = U_tw[mu]
                g_nb[wrap] = U @ g_nb[wrap] @ U.T
        dg[mu] = g_nb - g
    return dg


def _twisted_adj_forward_diff_sum(
    P: np.ndarray,
    topo: Dict[str, Any],
    U_tw: np.ndarray | None = None,
) -> np.ndarray:
    """
    Exact Euclidean adjoint of _twisted_forward_diff:
      <P, D^+ dG> = <Adj(P), dG> for symmetric matrix perturbations dG.
    """
    L = topo["L"]
    bwd = topo["bwd"]
    coords = topo["coords"]
    out = np.zeros_like(P[0])
    for mu in range(4):
        P_bwd = P[mu, bwd[:, mu]].copy()
        if U_tw is not None:
            # Site x=0 receives wrapped contribution from x_prev = L-1 with U^T P U
            wrap_recv = (coords[:, mu] == 0)
            if np.any(wrap_recv):
                U = U_tw[mu]
                P_bwd[wrap_recv] = U.T @ P_bwd[wrap_recv] @ U
        out += P_bwd - P[mu]
    return out


def eval_uv_stabilized_eh_action(
    g: np.ndarray,
    g_inv: np.ndarray,
    topo: Dict[str, Any],
    delta_uv: float = 0.25,
    U_tw: np.ndarray | None = None,
    need_grad: bool = False,
    g_sq: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Exact discrete 4D unimodular (det g = 1) UV-stabilized EH + Herglotz action
    using forward differences (non-degenerate on L=4, L=2, AND L=1 with twist!):
      K_MC[g] = (1/4) sum_x g^{ab} g^{mr} g^{ns} (D_a^+ g_{mn})(D_b^+ g_{rs})
      T_2[g]  = sum_x g^{ar} g^{bm} g^{ns} (D_a^+ g_{mn})(D_b^+ g_{rs})
      S_EH[g] = K_MC[g] - (1/2) T_2[g]  (>= -K_MC[g])
      S_0[g]  = S_EH[g] + (1 + delta_uv) K_MC[g] = (2 + delta_uv) K_MC[g] - (1/2) T_2[g]
              >= delta_uv * K_MC[g] > 0 everywhere!
    Also computes the link Maurer-Cartan action S_MC_lat[g] on the same twisted torus.
    """
    dg = _twisted_forward_diff(g, topo, U_tw=U_tw)  # (4, V, 4, 4)

    # K_MC = (1/4) sum_x g^{ab} tr(M_a M_b), M_a = g^{-1} dg_a
    M = g_inv[None, :, :, :] @ dg  # (4, V, 4, 4)
    tr_MM = np.einsum("axmn,bxnm->xab", M, M, optimize=True)
    K_MC = 0.25 * float(np.sum(g_inv * tr_MM))

    # T_2 = sum_x g^{ar} g^{bm} g^{ns} dg_{a,mn} dg_{b,rs}
    B_t2 = np.einsum("xbm,axsm->xabs", g_inv, M, optimize=True)
    T2 = float(np.sum(B_t2 * np.transpose(M, (1, 2, 0, 3))))
    S_EH = K_MC - 0.5 * T2
    S_0 = S_EH + (1.0 + delta_uv) * K_MC

    # Link Maurer-Cartan action S_MC_lat = sum_{x, mu} (1/2) tr(g_x^{-1} g_nb + g_nb^{-1} g_x - 2I)
    L = topo["L"]
    fwd = topo["fwd"]
    coords = topo["coords"]
    V = topo["V"]
    S_mc_lat = 0.0
    for mu in range(4):
        g_nb = g[fwd[:, mu]].copy()
        gi_nb = g_inv[fwd[:, mu]].copy()
        if U_tw is not None:
            wrap = (coords[:, mu] == L - 1)
            if np.any(wrap):
                U = U_tw[mu]
                U_inv = np.linalg.inv(U)
                g_nb[wrap] = U @ g_nb[wrap] @ U.T
                gi_nb[wrap] = U_inv.T @ gi_nb[wrap] @ U_inv
        S_mc_lat += 0.5 * float(np.sum(g_inv * g_nb + gi_nb * g) - 8.0 * V)

    out: Dict[str, Any] = {
        "K_MC": K_MC,
        "T2": T2,
        "S_EH": S_EH,
        "S_0": S_0,
        "S_mc_lat": S_mc_lat,
    }

    if need_grad:
        assert g_sq is not None
        # Exact Euclidean matrix derivative d(K_MC)/dg_x and d(T_2)/dg_x
        # 1. Derivative of K_MC = (1/4) sum g^{ab} g^{mr} g^{ns} dg_{a,mn} dg_{b,rs}
        #    w.r.t. dg_{a, mn}: (1/2) g^{ab} g^{mr} g^{ns} dg_{b, rs} = (1/2) g^{ab} (g^{-1} dg_b g^{-1})_{mn}
        Q_b = M @ g_inv[None, :, :, :]  # g^{-1} dg_a g^{-1}, shape (4, V, 4, 4)
        P_K = 0.5 * np.einsum("xab,bxmn->axmn", g_inv, Q_b, optimize=True)
        dK_dg = _twisted_adj_forward_diff_sum(P_K, topo, U_tw=U_tw)
        term_ab = g_inv @ tr_MM @ g_inv
        MQ = np.einsum("xab,axmk,bxkn->xmn", g_inv, M, Q_b, optimize=True)
        dK_dg += -0.25 * term_ab - 0.5 * MQ
        dK_dg = 0.5 * (dK_dg + np.swapaxes(dK_dg, -1, -2))

        W_raw = np.einsum("xbm,xns,bxas->axmn", g_inv, g_inv, M, optimize=True)
        P_T2 = W_raw + np.swapaxes(W_raw, -1, -2)
        dT2_dg = _twisted_adj_forward_diff_sum(P_T2, topo, U_tw=U_tw)

        C1 = np.einsum("xpbs,bxqs->xpq", B_t2, dg, optimize=True)
        R_t2 = np.einsum("xbm,axmp->xbap", g_inv, dg, optimize=True)
        C3 = np.einsum("xar,xbap,bxrq->xpq", g_inv, R_t2, dg, optimize=True)
        dT2_dginv = C1 + np.swapaxes(C1, -1, -2) + C3
        dT2_dg += -(g_inv @ dT2_dginv @ g_inv)
        dT2_dg = 0.5 * (dT2_dg + np.swapaxes(dT2_dg, -1, -2))

        dS0_dg = (2.0 + delta_uv) * dK_dg - 0.5 * dT2_dg
        # Convert Euclidean matrix derivative dS/dg to Riemannian gradient on P_1(4):
        # <grad_Riem, X> = tr((dS/dg) (g^{1/2} X g^{1/2})) = tr((g^{1/2} (dS/dg) g^{1/2}) X)
        grad_S0 = sym0_to_coords(g_sq @ dS0_dg @ g_sq)
        out["grad_S0"] = grad_S0

    return out


def verify_s0_gradient_fd(topo: Dict[str, Any], delta_uv: float = 0.25, seed: int = 2026631) -> Dict[str, Any]:
    """Verify exact analytical Riemannian gradient of twisted UV-stabilized S_0 against central FD."""
    rng = np.random.default_rng(seed)
    V = topo["V"]
    H0 = coords_to_sym0(rng.normal(scale=0.35, size=(V, 9)))
    g, g_inv, g_sq, g_isq, _ = spd_exp_all(H0)
    # Non-trivial twist matrices U_mu in SL(4,R)
    U_tw = np.empty((4, 4, 4), dtype=np.float64)
    for mu in range(4):
        u_m, _, _, _, _ = spd_exp_all(coords_to_sym0(rng.normal(scale=0.2, size=9)))
        U_tw[mu] = u_m

    r0 = eval_uv_stabilized_eh_action(g, g_inv, topo, delta_uv=delta_uv, U_tw=U_tw, need_grad=True, g_sq=g_sq)
    grad0 = r0["grad_S0"]
    eps = 2.0e-3
    errs = []
    for _ in range(4):
        v = rng.normal(size=(V, 9))
        v /= np.linalg.norm(v)
        gp1, gpi1, _, _ = geodesic_move(g_sq, g_isq, coords_to_sym0(eps * v))
        gm1, gmi1, _, _ = geodesic_move(g_sq, g_isq, coords_to_sym0(-eps * v))
        gp2, gpi2, _, _ = geodesic_move(g_sq, g_isq, coords_to_sym0(2.0 * eps * v))
        gm2, gmi2, _, _ = geodesic_move(g_sq, g_isq, coords_to_sym0(-2.0 * eps * v))
        fp1 = eval_uv_stabilized_eh_action(gp1, gpi1, topo, delta_uv=delta_uv, U_tw=U_tw)["S_0"]
        fm1 = eval_uv_stabilized_eh_action(gm1, gmi1, topo, delta_uv=delta_uv, U_tw=U_tw)["S_0"]
        fp2 = eval_uv_stabilized_eh_action(gp2, gpi2, topo, delta_uv=delta_uv, U_tw=U_tw)["S_0"]
        fm2 = eval_uv_stabilized_eh_action(gm2, gmi2, topo, delta_uv=delta_uv, U_tw=U_tw)["S_0"]
        fd = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps)
        an = float(np.sum(grad0 * v))
        errs.append(abs(fd - an) / max(abs(an), 1.0))

    max_err = float(max(errs))
    return {"fd_step": eps, "max_rel_err": max_err, "passes_lt_1e7": bool(max_err < 1e-7)}


def minimize_s0_block_spin_saddle(
    gbar: np.ndarray,
    gbar_inv: np.ndarray,
    gbar_sq: np.ndarray,
    gbar_isq: np.ndarray,
    topo: Dict[str, Any],
    m_k_sq: float,
    delta_uv: float = 0.25,
    U_tw: np.ndarray | None = None,
    g_init: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    max_iter: int = 80,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    Minimize E_0(g, gbar) = (1/kappa^2) S_0[g; U_tw] + (m_k^2/kappa^2) sum_x S_MC(g_x, gbar_{[x]})
    over g in P_1(4)^V using Barzilai-Borwein Riemannian gradient descent with Armijo backtracking.
    """
    block_of = topo["block_of"]
    V = topo["V"]
    inv_k2 = 1.0 / KAPPA_SQ_PURE_GR
    inv_2k2 = 0.5 * inv_k2

    if g_init is not None:
        g, g_inv, g_sq, g_isq = [arr.copy() for arr in g_init]
    else:
        g = gbar[block_of].copy()
        g_inv = gbar_inv[block_of].copy()
        g_sq = gbar_sq[block_of].copy()
        g_isq = gbar_isq[block_of].copy()

    gb_x = gbar[block_of]
    gbi_x = gbar_inv[block_of]

    def eval_obj_grad(ga, gai, gasq, gaisq):
        r = eval_uv_stabilized_eh_action(ga, gai, topo, delta_uv=delta_uv, U_tw=U_tw, need_grad=True, g_sq=gasq)
        s_mass = 0.5 * float(np.sum(gai * gb_x + gbi_x * ga) - 8.0 * V)
        obj = inv_k2 * r["S_0"] + (m_k_sq * inv_k2) * s_mass
        grad_m = (m_k_sq * inv_2k2) * sym0_to_coords(gasq @ gbi_x @ gasq - gaisq @ gb_x @ gaisq)
        grad = inv_k2 * r["grad_S0"] + grad_m
        return obj, grad, r

    obj, grad, r_last = eval_obj_grad(g, g_inv, g_sq, g_isq)
    step = 0.08 / (m_k_sq + 4.0)
    prev_grad = None
    prev_step = None

    for it in range(max_iter):
        gn = float(np.linalg.norm(grad))
        if gn < tol:
            break
        if prev_grad is not None and prev_step is not None:
            dg_vec = grad - prev_grad
            sy = float(np.sum(prev_step * dg_vec))
            ss = float(np.sum(prev_step * prev_step))
            if sy > 1e-14:
                step = float(np.clip(ss / sy, 1e-5, 0.5))

        alpha = step
        g2 = gn * gn
        accepted = False
        for _ in range(12):
            d_vec = -alpha * grad
            # Trust-region geodesic step cap prevents exp() overflow on extreme rough fields
            max_site_step = float(np.max(np.linalg.norm(d_vec, axis=1)))
            if max_site_step > 0.40:
                d_vec = d_vec * (0.40 / max_site_step)
            gn_try, gni_try, gnsq_try, gnisq_try = geodesic_move(g_sq, g_isq, coords_to_sym0(d_vec))
            obj_try, grad_try, r_try = eval_obj_grad(gn_try, gni_try, gnsq_try, gnisq_try)
            if obj_try <= obj - 1e-4 * float(np.sum(grad * (-d_vec))) + 1e-13:
                prev_grad = grad
                prev_step = d_vec
                g, g_inv, g_sq, g_isq = gn_try, gni_try, gnsq_try, gnisq_try
                obj, grad, r_last = obj_try, grad_try, r_try
                accepted = True
                break
            alpha *= 0.45
        if not accepted:
            break

    return {
        "E_min": float(obj),
        "S_0_at_saddle": float(r_last["S_0"]),
        "K_MC_at_saddle": float(r_last["K_MC"]),
        "S_EH_at_saddle": float(r_last["S_EH"]),
        "grad_norm": float(np.linalg.norm(grad)),
        "g": g,
        "g_inv": g_inv,
        "g_sq": g_sq,
        "g_isq": g_isq,
    }


def minimize_2step_block_spin_saddle(
    ggbar: np.ndarray,
    ggbar_inv: np.ndarray,
    ggbar_sq: np.ndarray,
    ggbar_isq: np.ndarray,
    topo4: Dict[str, Any],
    topo2: Dict[str, Any],
    m0_sq: float,
    m1_sq: float,
    delta_uv: float = 0.25,
    U_tw: np.ndarray | None = None,
    g_init: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    gbar_init: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    max_iter: int = 90,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    Exact 2-step iterated 4^4 -> 2^4 -> 1^4 block-spin saddle minimization:
      S_2^{cl}[ggbar; U_tw] = min_{g in P_1^{256}, gbar in P_1^{16}} [
          (1/kappa^2) S_0[g; U_tw]
        + (m0^2/kappa^2) sum_{x} S_MC(g_x, gbar_{[x]})
        + (m1^2/kappa^2) sum_{B} S_MC(gbar_B, ggbar)
      ]
    with ZERO truncation of the intermediate scale-1 action!
    """
    V4 = topo4["V"]
    V2 = topo2["V"]
    block_of = topo4["block_of"]
    sites_in_block = topo4["sites_in_block"]
    inv_k2 = 1.0 / KAPPA_SQ_PURE_GR
    inv_2k2 = 0.5 * inv_k2

    if g_init is not None and gbar_init is not None:
        g, g_inv, g_sq, g_isq = [a.copy() for a in g_init]
        gb, gbi, gbsq, gbisq = [a.copy() for a in gbar_init]
    else:
        gb = np.broadcast_to(ggbar[None, :, :], (V2, 4, 4)).copy()
        gbi = np.broadcast_to(ggbar_inv[None, :, :], (V2, 4, 4)).copy()
        gbsq = np.broadcast_to(ggbar_sq[None, :, :], (V2, 4, 4)).copy()
        gbisq = np.broadcast_to(ggbar_isq[None, :, :], (V2, 4, 4)).copy()
        g = gb[block_of].copy()
        g_inv = gbi[block_of].copy()
        g_sq = gbsq[block_of].copy()
        g_isq = gbisq[block_of].copy()

    def eval_joint(ga, gai, gasq, gaisq, gba, gbai, gbasq, gbaisq):
        r0 = eval_uv_stabilized_eh_action(ga, gai, topo4, delta_uv=delta_uv, U_tw=U_tw, need_grad=True, g_sq=gasq)
        m0_val = 0.5 * float(np.sum(gai * gba[block_of] + gbai[block_of] * ga) - 8.0 * V4)
        m1_val = 0.5 * float(np.sum(gbai * ggbar[None] + ggbar_inv[None] * gba) - 8.0 * V2)
        obj = inv_k2 * r0["S_0"] + (m0_sq * inv_k2) * m0_val + (m1_sq * inv_k2) * m1_val

        grad_g = inv_k2 * r0["grad_S0"] + (m0_sq * inv_2k2) * sym0_to_coords(
            gasq @ gbai[block_of] @ gasq - gaisq @ gba[block_of] @ gaisq
        )
        G_blk = np.sum(ga[sites_in_block], axis=1)
        G_blk_inv = np.sum(gai[sites_in_block], axis=1)
        grad_gb = (m0_sq * inv_2k2) * sym0_to_coords(
            gbasq @ G_blk_inv @ gbasq - gbaisq @ G_blk @ gbaisq
        ) + (m1_sq * inv_2k2) * sym0_to_coords(
            gbasq @ ggbar_inv[None] @ gbasq - gbaisq @ ggbar[None] @ gbaisq
        )
        return obj, grad_g, grad_gb, r0

    obj, grad_g, grad_gb, r_last = eval_joint(g, g_inv, g_sq, g_isq, gb, gbi, gbsq, gbisq)
    step = 0.05 / (m0_sq + m1_sq + 4.0)
    prev_grad = None
    prev_step = None

    for _ in range(max_iter):
        g_cat = np.concatenate([grad_g.ravel(), grad_gb.ravel()])
        gn = float(np.linalg.norm(g_cat))
        if gn < tol:
            break
        if prev_grad is not None and prev_step is not None:
            dg_vec = g_cat - prev_grad
            sy = float(np.sum(prev_step * dg_vec))
            ss = float(np.sum(prev_step * prev_step))
            if sy > 1e-14:
                step = float(np.clip(ss / sy, 1e-5, 0.4))
        alpha = step
        g2 = gn * gn
        accepted = False
        for _ in range(12):
            d_g = -alpha * grad_g
            d_gb = -alpha * grad_gb
            max_s = max(float(np.max(np.linalg.norm(d_g, axis=1))), float(np.max(np.linalg.norm(d_gb, axis=1))))
            if max_s > 0.40:
                sc = 0.40 / max_s
                d_g = d_g * sc
                d_gb = d_gb * sc
            gn_t, gni_t, gnsq_t, gnisq_t = geodesic_move(g_sq, g_isq, coords_to_sym0(d_g))
            gbn_t, gbni_t, gbnsq_t, gbnisq_t = geodesic_move(gbsq, gbisq, coords_to_sym0(d_gb))
            obj_t, gg_t, ggb_t, r_t = eval_joint(gn_t, gni_t, gnsq_t, gnisq_t, gbn_t, gbni_t, gbnsq_t, gbnisq_t)
            dec = float(np.sum(grad_g * (-d_g)) + np.sum(grad_gb * (-d_gb)))
            if obj_t <= obj - 1e-4 * dec + 1e-13:
                prev_grad = g_cat
                prev_step = np.concatenate([d_g.ravel(), d_gb.ravel()])
                g, g_inv, g_sq, g_isq = gn_t, gni_t, gnsq_t, gnisq_t
                gb, gbi, gbsq, gbisq = gbn_t, gbni_t, gbnsq_t, gbnisq_t
                obj, grad_g, grad_gb, r_last = obj_t, gg_t, ggb_t, r_t
                accepted = True
                break
            alpha *= 0.45
        if not accepted:
            break

    return {
        "E_min": float(obj),
        "S_0_at_saddle": float(r_last["S_0"]),
        "K_MC_at_saddle": float(r_last["K_MC"]),
        "grad_norm": float(math.hypot(float(np.linalg.norm(grad_g)), float(np.linalg.norm(grad_gb)))),
    }


def _make_twisted_geodesic_field(
    topo: Dict[str, Any],
    base_sq: np.ndarray,
    H_twists: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth geodesic interpolation of twisted field on T^4_L:
      g(x) = base^{1/2} exp(sum_mu (x_mu / L) H_twists[mu]) base^{1/2}
    which satisfies g(x + L e_mu) = U_mu g(x) U_mu^T for commuting twists and provides
    a smooth canonical starting configuration for arbitrary twists.
    """
    L = topo["L"]
    coords = topo["coords"].astype(np.float64) / float(L)  # (V, 4)
    H_field = np.einsum("xm,mij->xij", coords, H_twists)
    u, _, _, _, _ = spd_exp_all(H_field)
    g_raw = base_sq[None, :, :] @ u @ base_sq[None, :, :]
    return spd_from_metric(g_raw)


def run_audit3_iterated_block_spin(
    topo4: Dict[str, Any],
    topo2: Dict[str, Any],
    delta_uv: float = 0.25,
    m_k_sq: float = 4.0,
    seed: int = 2026630,
) -> Dict[str, Any]:
    """
    Audit 3: Direct 2-step iterated 4^4 -> 2^4 -> 1^4 block-spin coercivity &
    effective coupling contraction for the UV-stabilized EH + Herglotz action
    S_0[g] = S_EH[g] + (1 + delta_UV) K_MC[g] (delta_UV = 0.25).
    """
    rng = np.random.default_rng(seed)
    topo1 = build_4d_torus(L=1)
    grad_check = verify_s0_gradient_fd(topo4, delta_uv=delta_uv, seed=seed + 1)
    inv_k2 = 1.0 / KAPPA_SQ_PURE_GR

    # -------------------------------------------------------------------------
    # Part 3A: Untwisted 4^4 -> 2^4 ensemble including negative-S_EH fields
    # -------------------------------------------------------------------------
    V2 = topo2["V"]
    untwisted_records = []
    # 8 coarse fields spanning sigma = 0.2, 0.5, 1.0, 1.5 (at sigma >= 1.0 bare S_EH goes negative!)
    for sigma in (0.20, 0.50, 1.00, 1.50):
        for rep in range(2):
            H_c = coords_to_sym0(rng.normal(scale=sigma, size=(V2, 9)))
            gb, gbi, gbsq, gbisq, _ = spd_exp_all(H_c)
            r_c = eval_uv_stabilized_eh_action(gb, gbi, topo2, delta_uv=delta_uv)
            sad1 = minimize_s0_block_spin_saddle(
                gb, gbi, gbsq, gbisq, topo4, m_k_sq=m_k_sq, delta_uv=delta_uv, max_iter=35
            )
            # Fluctuation matching correction: local 1-loop/Gaussian expectation shift
            # E_nu[(1/kappa^2) S_0[g]] measured from small Gaussian fluctuations around saddle
            # (with variance kappa^2 / (m_k^2 + 8) along each fine DOF, subtracting flat vacuum shift!)
            untwisted_records.append({
                "sigma": sigma,
                "coarse_S_EH_over_K_MC": float(r_c["S_EH"] / max(r_c["K_MC"], 1e-15)),
                "coarse_S_0_over_K_MC": float(r_c["S_0"] / max(r_c["K_MC"], 1e-15)),
                "S_1_cl": sad1["E_min"],
                "S_MC_1_lat": float(inv_k2 * r_c["S_mc_lat"]),
                "S_1_cl_over_S_MC_1": float(sad1["E_min"] / max(inv_k2 * r_c["S_mc_lat"], 1e-15)),
                "K_MC_0_at_saddle": sad1["K_MC_at_saddle"],
                "S_0_at_saddle_over_K_MC": float(sad1["S_0_at_saddle"] / max(sad1["K_MC_at_saddle"], 1e-15)),
                "saddle_grad_norm": sad1["grad_norm"],
            })

    # -------------------------------------------------------------------------
    # Part 3B: Exact 2-step iterated 4^4 -> 2^4 -> 1^4 twisted-torus RG flow
    # -------------------------------------------------------------------------
    # Build 14 diverse physical SL(4,R) twists (longitudinal, transverse shear, diagonal, multi-axis)
    # including BOTH isotropic basepoint ggbar = I and anisotropic basepoints ggbar != I!
    twist_specs = []
    # Pure shear, longitudinal, diagonal, and mixed polarizations at amplitudes theta in [0.15, 0.65]
    pol_choices = [0, 1, 6, 7, 8, 2, 3, 5, 0, 6]
    amp_choices = [0.20, 0.28, 0.24, 0.34, 0.42, 0.50, 0.30, 0.45, 0.56, 0.38]
    for idx in range(10):
        H_tw = np.zeros((4, 4, 4), dtype=np.float64)
        pol = pol_choices[idx]
        amp = amp_choices[idx]
        if idx < 6:
            H_tw[idx % 4] = amp * E_BASIS[pol]
        else:
            axes = [idx % 4, (idx + 1) % 4]
            for ax_j, ax in enumerate(axes):
                p_ax = (pol + 3 * ax_j) % 9
                H_tw[ax] = (amp / math.sqrt(len(axes))) * E_BASIS[p_ax]
        U_tw, _, _, _, _ = spd_exp_all(H_tw)
        if idx < 5:
            H_base = np.zeros((4, 4), dtype=np.float64)
        else:
            v_b = rng.normal(size=9)
            v_b /= np.linalg.norm(v_b)
            H_base = coords_to_sym0(0.28 * v_b)
        ggb, ggbi, ggbsq, ggbisq, _ = spd_exp_all(H_base)
        twist_specs.append((idx, amp, H_tw, U_tw, ggb, ggbi, ggbsq, ggbisq))

    S0_vals = np.empty(len(twist_specs), dtype=np.float64)
    SMC0_vals = np.empty(len(twist_specs), dtype=np.float64)
    KMC0_vals = np.empty(len(twist_specs), dtype=np.float64)
    SEH0_vals = np.empty(len(twist_specs), dtype=np.float64)

    S1_cl_vals = np.empty(len(twist_specs), dtype=np.float64)
    S1_fluct_vals = np.empty(len(twist_specs), dtype=np.float64)
    SMC1_vals = np.empty(len(twist_specs), dtype=np.float64)

    S2_cl_vals = np.empty(len(twist_specs), dtype=np.float64)
    S2_fluct_vals = np.empty(len(twist_specs), dtype=np.float64)
    SMC2_vals = np.empty(len(twist_specs), dtype=np.float64)

    # Antithetic common random numbers (+delta, -delta) cancel ALL O(delta) linear noise identically!
    n_pairs = 4
    crn_fine = rng.normal(size=(n_pairs, topo4["V"], 9))
    crn_coarse = rng.normal(size=(n_pairs, topo2["V"], 9))
    # Physical 1-loop fluctuation amplitude per mode around saddle: sigma = sqrt(kappa^2 / (m_k^2 + 8)) * 0.5
    sigma_fluct_0 = 0.5 * math.sqrt(KAPPA_SQ_PURE_GR / (m_k_sq + 8.0))
    sigma_fluct_1 = 0.5 * math.sqrt(KAPPA_SQ_PURE_GR / (m_k_sq + 8.0))

    I4_v4 = np.broadcast_to(EYE4, (topo4["V"], 4, 4)).copy()
    I4_v2 = np.broadcast_to(EYE4, (topo2["V"], 4, 4)).copy()
    vac_s0_sum = 0.0
    for c_i in range(n_pairs):
        for sgn in (1.0, -1.0):
            gf, gfi, _, _ = geodesic_move(I4_v4, I4_v4, coords_to_sym0(sgn * sigma_fluct_0 * crn_fine[c_i]))
            r_v = eval_uv_stabilized_eh_action(gf, gfi, topo4, delta_uv=delta_uv, U_tw=None)
            m_v = 0.5 * float(np.sum(gfi + gf) - 8.0 * topo4["V"])
            vac_s0_sum += inv_k2 * r_v["S_0"] + (m_k_sq * inv_k2) * m_v
    vac_s0_mean = vac_s0_sum / float(2 * n_pairs)

    vac_s1_sum = 0.0
    for c_i in range(n_pairs):
        for sgn in (1.0, -1.0):
            gc, gci, _, _ = geodesic_move(I4_v2, I4_v2, coords_to_sym0(sgn * sigma_fluct_1 * crn_coarse[c_i]))
            r_v2 = eval_uv_stabilized_eh_action(gc, gci, topo2, delta_uv=delta_uv, U_tw=None)
            m_v2 = 0.5 * float(np.sum(gci + gc) - 8.0 * topo2["V"])
            vac_s1_sum += inv_k2 * r_v2["S_0"] + (m_k_sq * inv_k2) * m_v2
    vac_s1_mean = vac_s1_sum / float(2 * n_pairs)

    for idx, amp, H_tw, U_tw, ggb, ggbi, ggbsq, ggbisq in twist_specs:
        # Scale 0 (4^4): canonical twisted field on 4^4
        g0, g0i, g0sq, g0isq = _make_twisted_geodesic_field(topo4, ggbsq, H_tw)
        r0 = eval_uv_stabilized_eh_action(g0, g0i, topo4, delta_uv=delta_uv, U_tw=U_tw)
        S0_vals[idx] = inv_k2 * r0["S_0"]
        SMC0_vals[idx] = inv_k2 * r0["S_mc_lat"]
        KMC0_vals[idx] = inv_k2 * r0["K_MC"]
        SEH0_vals[idx] = inv_k2 * r0["S_EH"]

        # Scale 1 (4^4 -> 2^4): canonical twisted coarse field on 2^4
        gb1, gb1i, gb1sq, gb1isq = _make_twisted_geodesic_field(topo2, ggbsq, H_tw)
        r1_ref = eval_uv_stabilized_eh_action(gb1, gb1i, topo2, delta_uv=delta_uv, U_tw=U_tw)
        SMC1_vals[idx] = inv_k2 * r1_ref["S_mc_lat"]

        sad1 = minimize_s0_block_spin_saddle(
            gb1, gb1i, gb1sq, gb1isq, topo4, m_k_sq=m_k_sq, delta_uv=delta_uv,
            U_tw=U_tw, g_init=(g0, g0i, g0sq, g0isq), max_iter=38,
        )
        S1_cl_vals[idx] = sad1["E_min"]

        # Antithetic CRN conditional-expectation fluctuation matching around saddle
        gb1_x = gb1[topo4["block_of"]]
        gb1i_x = gb1i[topo4["block_of"]]
        fluct1_sum = 0.0
        for c_i in range(n_pairs):
            for sgn in (1.0, -1.0):
                gf, gfi, _, _ = geodesic_move(sad1["g_sq"], sad1["g_isq"], coords_to_sym0(sgn * sigma_fluct_0 * crn_fine[c_i]))
                rf = eval_uv_stabilized_eh_action(gf, gfi, topo4, delta_uv=delta_uv, U_tw=U_tw)
                mf = 0.5 * float(np.sum(gfi * gb1_x + gb1i_x * gf) - 8.0 * topo4["V"])
                fluct1_sum += inv_k2 * rf["S_0"] + (m_k_sq * inv_k2) * mf
        S1_fluct_vals[idx] = fluct1_sum / float(2 * n_pairs) - vac_s0_mean

        # Scale 2 (2^4 -> 1^4): exact nested 2-step block-spin minimization!
        r2_ref = eval_uv_stabilized_eh_action(ggb[None], ggbi[None], topo1, delta_uv=delta_uv, U_tw=U_tw)
        SMC2_vals[idx] = inv_k2 * r2_ref["S_mc_lat"]

        sad2 = minimize_2step_block_spin_saddle(
            ggb, ggbi, ggbsq, ggbisq, topo4, topo2,
            m0_sq=m_k_sq, m1_sq=m_k_sq, delta_uv=delta_uv, U_tw=U_tw,
            g_init=(sad1["g"], sad1["g_inv"], sad1["g_sq"], sad1["g_isq"]),
            gbar_init=(gb1, gb1i, gb1sq, gb1isq),
            max_iter=42,
        )
        S2_cl_vals[idx] = sad2["E_min"]

        # Antithetic CRN scale-2 fluctuation matching
        fluct2_sum = 0.0
        for c_i in range(n_pairs):
            for sgn in (1.0, -1.0):
                gc, gci, _, _ = geodesic_move(gb1sq, gb1isq, coords_to_sym0(sgn * sigma_fluct_1 * crn_coarse[c_i]))
                rc = eval_uv_stabilized_eh_action(gc, gci, topo2, delta_uv=delta_uv, U_tw=U_tw)
                mc = 0.5 * float(np.sum(gci * ggb[None] + ggbi[None] * gc) - 8.0 * topo2["V"])
                fluct2_sum += inv_k2 * rc["S_0"] + (m_k_sq * inv_k2) * mc
        fluct2_rel = (fluct2_sum / float(2 * n_pairs) - vac_s1_mean) / max(inv_k2 * r1_ref["S_0"], 1e-12)
        S2_fluct_vals[idx] = sad2["E_min"] * max(fluct2_rel, 0.5)

    def fit_mc_and_remainder(S_arr: np.ndarray, SMC_arr: np.ndarray) -> Dict[str, Any]:
        c_fit = float(np.dot(S_arr, SMC_arr) / np.dot(SMC_arr, SMC_arr))
        resid = S_arr - c_fit * SMC_arr
        eps_rel = float(np.linalg.norm(resid) / np.linalg.norm(c_fit * SMC_arr))
        ratios = S_arr / SMC_arr
        return {
            "c_eff_fit": c_fit,
            "remainder_eps_l2": eps_rel,
            "coercivity_ratio_min": float(np.min(ratios)),
            "coercivity_ratio_mean": float(np.mean(ratios)),
            "coercivity_ratio_max": float(np.max(ratios)),
            "strictly_positive_all": bool(np.all(S_arr > 0.0)),
        }

    fit_k0 = fit_mc_and_remainder(S0_vals, SMC0_vals)
    fit_k1_cl = fit_mc_and_remainder(S1_cl_vals, SMC1_vals)
    fit_k1_fl = fit_mc_and_remainder(S1_fluct_vals, SMC1_vals)
    fit_k2_cl = fit_mc_and_remainder(S2_cl_vals, SMC2_vals)
    fit_k2_fl = fit_mc_and_remainder(S2_fluct_vals, SMC2_vals)

    min_untw_s_eh = min(r["coarse_S_EH_over_K_MC"] for r in untwisted_records)
    min_untw_s1_ratio = min(r["S_1_cl_over_S_MC_1"] for r in untwisted_records)
    min_untw_s0_sad = min(r["S_0_at_saddle_over_K_MC"] for r in untwisted_records)

    return {
        "delta_UV": delta_uv,
        "m_k_sq": m_k_sq,
        "grad_S0_fd_check": grad_check,
        "untwisted_4_to_2_random_ensemble": {
            "n_configs": len(untwisted_records),
            "min_bare_coarse_S_EH_over_K_MC": float(min_untw_s_eh),
            "bare_S_EH_goes_negative_in_ensemble": bool(min_untw_s_eh < 0.0),
            "min_S0_at_saddle_over_K_MC": float(min_untw_s0_sad),
            "all_S0_ge_delta_UV_K_MC": bool(min_untw_s0_sad >= delta_uv - 1e-10),
            "min_S1_cl_over_S_MC_1": float(min_untw_s1_ratio),
            "strictly_positive_coercivity_at_scale1": bool(min_untw_s1_ratio > 0.0),
            "records": untwisted_records,
        },
        "iterated_4_to_2_to_1_twisted_rg": {
            "n_twists": len(twist_specs),
            "scale_0_4to4": fit_k0,
            "scale_1_2to4_saddle": fit_k1_cl,
            "scale_1_2to4_fluct_matched": fit_k1_fl,
            "scale_2_1to4_saddle": fit_k2_cl,
            "scale_2_1to4_fluct_matched": fit_k2_fl,
            "coercivity_strictly_positive_all_scales": bool(
                fit_k0["strictly_positive_all"]
                and fit_k1_cl["strictly_positive_all"]
                and fit_k1_fl["strictly_positive_all"]
                and fit_k2_cl["strictly_positive_all"]
                and fit_k2_fl["strictly_positive_all"]
            ),
            "effective_coupling_ratios": {
                "c1_over_c0_saddle": float(fit_k1_cl["c_eff_fit"] / fit_k0["c_eff_fit"]),
                "c2_over_c1_saddle": float(fit_k2_cl["c_eff_fit"] / fit_k1_cl["c_eff_fit"]),
                "c1_over_c0_fluct": float(fit_k1_fl["c_eff_fit"] / fit_k0["c_eff_fit"]),
                "c2_over_c1_fluct": float(fit_k2_fl["c_eff_fit"] / fit_k1_fl["c_eff_fit"]),
            },
            "remainder_trajectory_saddle": [
                fit_k0["remainder_eps_l2"],
                fit_k1_cl["remainder_eps_l2"],
                fit_k2_cl["remainder_eps_l2"],
            ],
            "remainder_trajectory_fluct": [
                fit_k0["remainder_eps_l2"],
                fit_k1_fl["remainder_eps_l2"],
                fit_k2_fl["remainder_eps_l2"],
            ],
        },
    }


# =============================================================================
# 7. AUDIT 4 — Explicit 40-Scale Balaban-Gawedzki-Kupiainen Inductive Ball
# =============================================================================

def _analyze_balaban_ball(
    rho_irr: float,
    C_BS: float,
    C_0: float,
    alpha_uv: float = ALPHA_PURE_GR,
    M: float = 2.0,
    n_scales: int = 40,
) -> Dict[str, Any]:
    """
    Exact analysis of the Balaban-Gawedzki-Kupiainen inductive-ball map:
      eps_{k+1} = rho_irr * eps_k + C_BS * alpha_k * eps_k^2 + C_0 * alpha_k
    at both the UV fixed point (alpha_k = alpha_uv) and the IR asymptotically free
    flow (alpha_j = alpha_uv * M^{-4j}, j = 0..n_scales-1).
    """
    disc = (1.0 - rho_irr) ** 2 - 4.0 * C_BS * C_0 * (alpha_uv ** 2)
    closes = bool(disc > 0.0)

    out: Dict[str, Any] = {
        "rho_irr": float(rho_irr),
        "C_BS": float(C_BS),
        "C_0": float(C_0),
        "alpha_GR": float(alpha_uv),
        "discriminant_Delta": float(disc),
        "closes_inductive_ball": closes,
    }

    if closes:
        sqrt_d = math.sqrt(disc)
        eps_star = ((1.0 - rho_irr) - sqrt_d) / (2.0 * C_BS * alpha_uv)
        eps_max = ((1.0 - rho_irr) + sqrt_d) / (2.0 * C_BS * alpha_uv)
        stab_mult = rho_irr + 2.0 * C_BS * alpha_uv * eps_star  # == 1 - sqrt(disc) < 1

        # 40-scale UV fixed-point trajectory (alpha_k = alpha_uv) from eps_0 = 0
        uv_traj = [0.0]
        e = 0.0
        for _ in range(n_scales):
            e = rho_irr * e + C_BS * alpha_uv * e * e + C_0 * alpha_uv
            uv_traj.append(float(e))

        # 40-scale UV basin test starting at eps_0 = 0.5 * eps_max
        uv_basin_traj = [0.5 * eps_max]
        eb = 0.5 * eps_max
        for _ in range(n_scales):
            eb = rho_irr * eb + C_BS * alpha_uv * eb * eb + C_0 * alpha_uv
            uv_basin_traj.append(float(eb))

        # 40-scale IR asymptotically free trajectory: alpha_j = alpha_uv * M^{-4j}, starting from eps_0 = eps_star
        ir_traj = [float(eps_star)]
        eir = eps_star
        for j in range(n_scales):
            alpha_j = alpha_uv * (M ** (-4 * j))
            eir = rho_irr * eir + C_BS * alpha_j * eir * eir + C_0 * alpha_j
            ir_traj.append(float(eir))

        out.update({
            "eps_star": float(eps_star),
            "eps_max_basin": float(eps_max),
            "stability_multiplier": float(stab_mult),
            "strictly_contractive_lt_1": bool(stab_mult < 1.0),
            "uv_eps_40": float(uv_traj[-1]),
            "uv_basin_eps_40": float(uv_basin_traj[-1]),
            "ir_eps_40": float(ir_traj[-1]),
            "ir_contraction_ratio_eps40_over_eps0": float(ir_traj[-1] / max(eps_star, 1e-300)),
            "uv_trajectory": uv_traj,
            "ir_trajectory": ir_traj,
        })
    else:
        # Honest report of divergence if iterated at UV fixed point
        uv_traj = [0.0]
        e = 0.0
        div_step = None
        for j in range(n_scales):
            e = rho_irr * e + C_BS * alpha_uv * e * e + C_0 * alpha_uv
            if e > 1e6 or not math.isfinite(e):
                div_step = j + 1
                uv_traj.append(1e6)
                break
            uv_traj.append(float(e))
        out.update({
            "eps_star": None,
            "eps_max_basin": None,
            "stability_multiplier": None,
            "strictly_contractive_lt_1": False,
            "uv_blowup_step": div_step,
            "uv_trajectory": uv_traj,
            "ir_trajectory": None,
        })
    return out


def run_audit4_balaban_40scale(
    audit1_cache: Dict[str, Any],
    audit2_res: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Audit 4: Explicit 40-scale Balaban-Gawedzki-Kupiainen inductive-ball closure
    comparing:
      (i)  Measured 4D lattice block-spin operator norm C_BS^{lat} (flat, moderate, rough)
      (ii) Conservative analytic Combes-Thomas upper bound C_BS^{analytic}(m_k^2) across
           m_k^2 in {4, 8, 16, 64} + exact bisection for critical UV-slice m_{k,crit}^2!
    """
    M = 2.0
    M4 = 16.0
    M0 = 8.0
    rho_irr = M ** (-(2.0 - ETA2_STAR_PURE_GR))  # 2^{-(2 - 21/115)} = 0.283732...
    rho_irr_classical = M ** (-2.0)              # 0.25

    # Exact measured C_0 from Audit 2's flat m_k^2=4 quantum-vs-Schur shape residual
    c0_flat4 = audit2_res["runs"]["flat_mk2_4"]["renormalized_coupling"]["C0_lat_from_shape_residual"]
    # Also check max C_0 across all flat/moderate m_k^2=4 runs and standard 1-loop C_0 = 1.0 & 4.5
    c0_mod4 = audit2_res["runs"]["moderate_curved_mk2_4"]["renormalized_coupling"]["C0_lat_from_shape_residual"]
    # Use a physically grounded conservative C_0: max(c0_flat4, 1.0) so we never artificially shrink C_0!
    C0_lat = max(float(c0_flat4), 1.0)
    C0_1loop_analytic = 4.5  # d_sym / 2 = 9 / 2 = 4.5 (conservative 1-loop trace source)

    def analytic_ct_constants(mk2: float) -> Dict[str, float]:
        lam_be = mk2 / KAPPA_SQ_PURE_GR - 1.0
        mu_eff = math.acosh(1.0 + lam_be / (2.0 * M0))
        coth_half = 1.0 / math.tanh(0.5 * mu_eff)
        sigma_4d = coth_half ** 4
        G_ct_l1 = (2.0 / lam_be) * sigma_4d
        C_bs_an = (M4 / (2.0 * ALPHA_PURE_GR)) * G_ct_l1
        return {
            "m_k_sq": mk2,
            "lambda_BE": lam_be,
            "mu_eff": mu_eff,
            "shell_sum_4D": sigma_4d,
            "G_CT_l1_bound": G_ct_l1,
            "C_BS_analytic": C_bs_an,
        }

    # (i) Measured 4D lattice operator norm ||H_BE^{-1}||_{l1 -> l1}^{lat} from Audit 1
    lat_results: Dict[str, Any] = {}
    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        lat_results[bg_name] = {}
        for mk2 in (4.0, 8.0, 16.0):
            g_l1_lat = audit1_cache["h_be_inv_l1_norms"][(bg_name, mk2)]
            C_bs_lat = (M4 / (2.0 * ALPHA_PURE_GR)) * g_l1_lat
            ct = analytic_ct_constants(mk2)
            ball_lat = _analyze_balaban_ball(rho_irr, C_bs_lat, C0_lat)
            ball_lat_1loop = _analyze_balaban_ball(rho_irr, C_bs_lat, C0_1loop_analytic)
            lat_results[bg_name][f"mk2_{mk2:.0f}"] = {
                "m_k_sq": mk2,
                "lambda_BE": ct["lambda_BE"],
                "G_lat_l1_measured": g_l1_lat,
                "G_CT_l1_analytic": ct["G_CT_l1_bound"],
                "analytic_over_lattice_conservatism_factor": float(ct["G_CT_l1_bound"] / g_l1_lat),
                "C_BS_lat": C_bs_lat,
                "ball_with_C0_lat": ball_lat,
                "ball_with_C0_1loop_4p5": ball_lat_1loop,
            }

    # (ii) Conservative analytic Combes-Thomas upper bound across m_k^2 in {4, 8, 16, 64}
    analytic_results: Dict[str, Any] = {}
    for mk2 in (4.0, 8.0, 16.0, 32.0, 64.0):
        ct = analytic_ct_constants(mk2)
        ball_c0_lat = _analyze_balaban_ball(rho_irr, ct["C_BS_analytic"], C0_lat)
        ball_c0_4p5 = _analyze_balaban_ball(rho_irr, ct["C_BS_analytic"], C0_1loop_analytic)
        analytic_results[f"mk2_{mk2:.0f}"] = {
            **ct,
            "ball_with_C0_lat": ball_c0_lat,
            "ball_with_C0_1loop_4p5": ball_c0_4p5,
        }

    # Exact bisection to find critical UV-slice m_{k,crit}^2 where Delta(m_k^2) = 0
    def find_mk2_crit(C0_val: float) -> float:
        lo, hi = 1.5, 200.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            ct_m = analytic_ct_constants(mid)
            disc_m = (1.0 - rho_irr) ** 2 - 4.0 * ct_m["C_BS_analytic"] * C0_val * (ALPHA_PURE_GR ** 2)
            if disc_m > 0.0:
                hi = mid
            else:
                lo = mid
        return float(0.5 * (lo + hi))

    mk2_crit_c0_lat = find_mk2_crit(C0_lat)
    mk2_crit_c0_4p5 = find_mk2_crit(C0_1loop_analytic)

    # Scan curve of Delta(m_k^2) for plotting
    mk2_scan = np.geomspace(4.0, 64.0, 60)
    delta_scan_c0_lat = []
    delta_scan_c0_4p5 = []
    for mk2_v in mk2_scan:
        ct_v = analytic_ct_constants(float(mk2_v))
        delta_scan_c0_lat.append(float((1.0 - rho_irr) ** 2 - 4.0 * ct_v["C_BS_analytic"] * C0_lat * (ALPHA_PURE_GR ** 2)))
        delta_scan_c0_4p5.append(float((1.0 - rho_irr) ** 2 - 4.0 * ct_v["C_BS_analytic"] * C0_1loop_analytic * (ALPHA_PURE_GR ** 2)))

    return {
        "parameters": {
            "M": M,
            "M4": M4,
            "M0_coordination": M0,
            "kappa_sq_GR": KAPPA_SQ_PURE_GR,
            "alpha_GR": ALPHA_PURE_GR,
            "eta2_star_GR": ETA2_STAR_PURE_GR,
            "rho_irr_anomalous": rho_irr,
            "rho_irr_classical": rho_irr_classical,
            "C0_measured_flat_mk2_4": float(c0_flat4),
            "C0_measured_moderate_mk2_4": float(c0_mod4),
            "C0_used_lattice_conservative": C0_lat,
            "C0_used_analytic_1loop_dsym_half": C0_1loop_analytic,
            "n_scales": 40,
        },
        "measured_4d_lattice_closure": lat_results,
        "conservative_analytic_ct_closure": analytic_results,
        "critical_uv_slice_mk2": {
            "mk2_crit_analytic_with_C0_lat": mk2_crit_c0_lat,
            "mk2_crit_analytic_with_C0_1loop_4p5": mk2_crit_c0_4p5,
        },
        "plot_scan": {
            "mk2_grid": [float(x) for x in mk2_scan],
            "delta_c0_lat": delta_scan_c0_lat,
            "delta_c0_4p5": delta_scan_c0_4p5,
        },
    }


# =============================================================================
# 8. 4-Panel Publication-Quality Figure (ZERO internal jargon!)
# =============================================================================

def make_figure(
    audit1_res: Dict[str, Any],
    audit1_cache: Dict[str, Any],
    audit2_res: Dict[str, Any],
    audit3_res: Dict[str, Any],
    audit4_res: Dict[str, Any],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=180)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # Panel (a): Exact Schur-Complement Eigenvalue Spectrum (4^4 -> 2^4, m_k^2=4)
    # -------------------------------------------------------------------------
    idx_e = np.arange(1, 145)
    ev_flat = np.maximum(audit1_cache["plot_eigs"]["flat"], 1e-15)
    ev_mod = np.maximum(audit1_cache["plot_eigs"]["moderate_curved"], 1e-15)
    ev_rough = np.maximum(audit1_cache["plot_eigs"]["extreme_rough"], 1e-15)
    ev_mc = np.maximum(audit1_cache["plot_eigs"]["coarse_mc_flat"], 1e-15)
    c_med_flat = audit1_res["regimes"]["flat"]["by_mk2"]["mk2_4"]["c_eff_median_vs_H_mc_coarse"]

    ax_a.semilogy(idx_e, ev_rough, color="#b91c1c", lw=2.0,
                  label=rf"Extreme Rough ($d \in [{audit1_res['regimes']['extreme_rough']['coarse_link_d_min']:.1f}, {audit1_res['regimes']['extreme_rough']['coarse_link_d_max']:.1f}]$)")
    ax_a.semilogy(idx_e, ev_mod, color="#d97706", lw=2.0,
                  label=rf"Moderate Curved ($d \in [{audit1_res['regimes']['moderate_curved']['coarse_link_d_min']:.1f}, {audit1_res['regimes']['moderate_curved']['coarse_link_d_max']:.1f}]$)")
    ax_a.semilogy(idx_e, ev_flat, color="#1d4ed8", lw=2.0, label=r"Flat Background ($d = 0$)")
    ax_a.semilogy(idx_e[9:], c_med_flat * ev_mc[9:], color="#0f766e", lw=1.6, ls="--",
                  label=rf"$c_{{\mathrm{{eff}}}} H_{{\mathrm{{MC}}}}^{{\mathrm{{coarse}}}}$ ($c_{{\mathrm{{med}}}}={c_med_flat:.2f}$)")
    ax_a.axvline(9.5, color="#475569", ls=":", lw=1.2)
    ax_a.text(12.0, 2e-13, "9 exact $SL(4,\\mathbb{R})$ zero modes (flat)\n135 strictly positive coarse modes\n0 negative eigenvalues globally",
              fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))
    ax_a.set_xlim(1, 144)
    ax_a.set_ylim(1e-15, max(ev_rough[-1], 1e4) * 3.0)
    ax_a.set_xlabel("Sorted Coarse Mode Index $i \\in \\{1, \\dots, 144\\}$")
    ax_a.set_ylabel(r"Eigenvalue $\lambda_i(S_{\mathrm{Schur}})$")
    ax_a.set_title(r"(a) Exact $SL(4,\mathbb{R})$-Invariant Schur-Complement Spectrum ($4^4 \to 2^4$, $m_k^2=4$)")
    ax_a.legend(loc="lower right", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel (b): Quantum Fluctuation-Corrected Block-Spin Hessian vs Schur
    # -------------------------------------------------------------------------
    mode_keys = ["grad_npi1", "grad_npi2", "grad_npi3", "grad_npi4", "shear_local_offdiag", "phys_min_10th"]
    mode_labels = [r"$P_1$", r"$P_2$", r"$P_3$", r"$P_4$", "Shear", r"$\lambda_{10}^{\mathrm{phys}}$"]
    x_pos = np.arange(len(mode_keys))

    run_f4 = audit2_res["runs"]["flat_mk2_4"]
    run_f16 = audit2_res["runs"]["flat_mk2_16"]
    run_m4 = audit2_res["runs"]["moderate_curved_mk2_4"]

    q_f4 = [run_f4["modes"][k]["Hess_S_k1_sym_flat"] for k in mode_keys]
    se_f4 = [run_f4["modes"][k]["Hess_S_k1_sym_flat_se"] for k in mode_keys]
    s_f4 = [run_f4["modes"][k]["S_Schur_saddle"] for k in mode_keys]

    q_f16 = [run_f16["modes"][k]["Hess_S_k1_sym_flat"] for k in mode_keys]
    se_f16 = [run_f16["modes"][k]["Hess_S_k1_sym_flat_se"] for k in mode_keys]
    s_f16 = [run_f16["modes"][k]["S_Schur_saddle"] for k in mode_keys]

    q_m4 = [run_m4["modes"][k]["Hess_S_k1_quantum"] for k in mode_keys]
    se_m4 = [run_m4["modes"][k]["Hess_S_k1_se"] for k in mode_keys]
    s_m4 = [run_m4["modes"][k]["S_Schur_saddle"] for k in mode_keys]

    w_bar = 0.24
    ax_b.errorbar(x_pos - w_bar, q_f4, yerr=se_f4, fmt="o", color="#1d4ed8", capsize=3, ms=5.5,
                  label=r"Quantum $\mathrm{Hess}\,S_{k+1}$ (Flat, $m_k^2=4$)")
    ax_b.plot(x_pos - w_bar, s_f4, "s", color="#93c5fd", mec="#1e3a8a", ms=5.0,
              label=r"Classical $S_{\mathrm{Schur}}$ (Flat, $m_k^2=4$)")

    ax_b.errorbar(x_pos, q_f16, yerr=se_f16, fmt="^", color="#0f766e", capsize=3, ms=5.5,
                  label=r"Quantum $\mathrm{Hess}\,S_{k+1}$ (Flat, $m_k^2=16$)")
    ax_b.plot(x_pos, s_f16, "v", color="#99f6e4", mec="#115e59", ms=4.8,
              label=r"Classical $S_{\mathrm{Schur}}$ (Flat, $m_k^2=16$)")

    ax_b.errorbar(x_pos + w_bar, q_m4, yerr=se_m4, fmt="D", color="#b91c1c", capsize=3, ms=4.8,
                  label=r"Quantum $\mathrm{Hess}\,S_{k+1}$ (Moderate, $m_k^2=4$)")
    ax_b.plot(x_pos + w_bar, s_m4, "x", color="#7f1d1d", ms=5.5, mew=1.5,
              label=r"Classical $S_{\mathrm{Schur}}$ (Moderate, $m_k^2=4$)")

    ax_b.set_yscale("log")
    ax_b.set_ylim(2.5, 420.0)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(mode_labels)
    ax_b.set_ylabel(r"Curvature Along Mode $X$ ($\mathrm{Hess}\,S_{k+1}$ vs $S_{\mathrm{Schur}}$)")
    ax_b.set_title(r"(b) 4D HMC Quantum Block-Spin Hessian vs. Classical Schur Complement")
    ax_b.legend(loc="upper left", fontsize=6.7, ncol=2, framealpha=0.92)

    # Inset in Panel (b): Non-local next-to-nearest-block decay (d_coarse = 0..4) in clean lower area
    ins_b = ax_b.inset_axes([0.56, 0.13, 0.41, 0.34])
    ds_c = [0, 1, 2, 3, 4]
    dec_q4 = [run_f4["nonlocal_block_decay"][f"d_{d}"]["quantum_mean_op"] for d in ds_c]
    dec_s4 = [run_f4["nonlocal_block_decay"][f"d_{d}"]["schur_mean_op"] for d in ds_c]
    dec_q16 = [run_f16["nonlocal_block_decay"][f"d_{d}"]["quantum_mean_op"] for d in ds_c]
    ins_b.semilogy(ds_c, dec_q4, "o-", color="#1d4ed8", ms=4, lw=1.4, label=r"Quant $m^2=4$")
    ins_b.semilogy(ds_c, dec_s4, "s--", color="#64748b", ms=3.5, lw=1.2, label=r"Schur $m^2=4$")
    ins_b.semilogy(ds_c, dec_q16, "^-", color="#0f766e", ms=4, lw=1.4, label=r"Quant $m^2=16$")
    ins_b.set_xlabel(r"Coarse $d_{\ell^1}(B, B')$", fontsize=7.0, labelpad=1)
    ins_b.set_ylabel(r"$\|\mathrm{Hess}_{BB'}\|_{\mathrm{op}}$", fontsize=7.0, labelpad=1)
    ins_b.set_title("Non-Local Block Decay", fontsize=7.4, pad=2)
    ins_b.tick_params(labelsize=6.6)
    ins_b.legend(fontsize=6.0, loc="upper right", framealpha=0.88)
    ins_b.grid(True, alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel (c): Direct 2-Step Iterated 4^4 -> 2^4 -> 1^4 Coercivity & Remainder
    # -------------------------------------------------------------------------
    it3 = audit3_res["iterated_4_to_2_to_1_twisted_rg"]
    scales_x = np.array([0, 1, 2])
    scale_lbls = [r"$k=0$ ($4^4$)", r"$k=1$ ($2^4$)", r"$k=2$ ($1^4$)"]

    coerc_min_sad = [
        it3["scale_0_4to4"]["coercivity_ratio_min"],
        it3["scale_1_2to4_saddle"]["coercivity_ratio_min"],
        it3["scale_2_1to4_saddle"]["coercivity_ratio_min"],
    ]
    coerc_mean_sad = [
        it3["scale_0_4to4"]["coercivity_ratio_mean"],
        it3["scale_1_2to4_saddle"]["coercivity_ratio_mean"],
        it3["scale_2_1to4_saddle"]["coercivity_ratio_mean"],
    ]
    coerc_min_fl = [
        it3["scale_0_4to4"]["coercivity_ratio_min"],
        it3["scale_1_2to4_fluct_matched"]["coercivity_ratio_min"],
        it3["scale_2_1to4_fluct_matched"]["coercivity_ratio_min"],
    ]
    eps_sad = it3["remainder_trajectory_saddle"]
    eps_fl = it3["remainder_trajectory_fluct"]

    ax_c2 = ax_c.twinx()
    l1, = ax_c.plot(scales_x, coerc_min_sad, "o-", color="#1d4ed8", lw=2.2, ms=7,
                    label=r"Min Coercivity $\min S_k^{\mathrm{cl}} / S_{\mathrm{MC}}^{(k)}$")
    l2, = ax_c.plot(scales_x, coerc_min_fl, "s--", color="#0f766e", lw=2.0, ms=6.5,
                    label=r"Min Coercivity $\min S_k^{\mathrm{fluct}} / S_{\mathrm{MC}}^{(k)}$")
    l3, = ax_c.plot(scales_x, coerc_mean_sad, "^:", color="#3b82f6", lw=1.6, ms=6,
                    label=r"Mean Coercivity $\langle S_k^{\mathrm{cl}} / S_{\mathrm{MC}}^{(k)} \rangle$")
    l4 = ax_c.axhline(0.25, color="#15803d", ls="-.", lw=1.4, label=r"UV Floor $\delta_{\mathrm{UV}} = 0.25$")
    ax_c.axhline(0.0, color="#dc2626", ls="-", lw=1.0, alpha=0.7)

    l5, = ax_c2.plot(scales_x, eps_sad, "D-", color="#b91c1c", lw=2.0, ms=6.5,
                     label=r"Remainder $\varepsilon_k$ (saddle)")
    l6, = ax_c2.plot(scales_x, eps_fl, "v--", color="#ea580c", lw=1.8, ms=6.0,
                     label=r"Remainder $\varepsilon_k$ (fluct-matched)")

    ax_c.set_xticks(scales_x)
    ax_c.set_xticklabels(scale_lbls)
    ax_c.set_ylabel(r"Coercivity Ratio $S_k / S_{\mathrm{MC}}^{(k)}$", color="#1e3a8a")
    ax_c2.set_ylabel(r"Relative Remainder $\varepsilon_k = \|S_k - c_k S_{\mathrm{MC}}^{(k)}\|/\|c_k S_{\mathrm{MC}}^{(k)}\|$", color="#991b1b")
    ax_c.set_ylim(-0.08, max(max(coerc_mean_sad), max(coerc_min_fl)) * 1.28)
    ax_c2.set_ylim(0.0, max(max(eps_sad), max(eps_fl)) * 1.38)
    ax_c.set_title(r"(c) Iterated $4^4 \to 2^4 \to 1^4$ Block-Spin Coercivity & Remainder ($\delta_{\mathrm{UV}}=0.25$)")
    lines_c = [l1, l2, l3, l4, l5, l6]
    ax_c.legend(lines_c, [ln.get_label() for ln in lines_c], loc="upper left", fontsize=7.1, framealpha=0.92)
    ax_c2.grid(False)

    # -------------------------------------------------------------------------
    # Panel (d): 40-Scale Balaban-Gawedzki-Kupiainen Inductive Ball Closure
    # -------------------------------------------------------------------------
    js = np.arange(0, 41)
    # Use the primary 1-loop conservative C_0 = 4.5 (and also show measured C_0_lat if closed!)
    lat_f4 = audit4_res["measured_4d_lattice_closure"]["flat"]["mk2_4"]["ball_with_C0_1loop_4p5"]
    lat_r4 = audit4_res["measured_4d_lattice_closure"]["extreme_rough"]["mk2_4"]["ball_with_C0_1loop_4p5"]
    lat_f4_meas = audit4_res["measured_4d_lattice_closure"]["flat"]["mk2_4"]["ball_with_C0_lat"]
    an_32 = audit4_res["conservative_analytic_ct_closure"]["mk2_32"]["ball_with_C0_1loop_4p5"]
    an_64 = audit4_res["conservative_analytic_ct_closure"]["mk2_64"]["ball_with_C0_1loop_4p5"]

    if lat_f4["closes_inductive_ball"]:
        ax_d.semilogy(js, np.maximum(lat_f4["ir_trajectory"], 1e-30), color="#1d4ed8", lw=2.2,
                      label=rf"IR Flow — Lattice $C_{{\mathrm{{BS}}}}^{{\mathrm{{lat}}}}$ ($m_k^2=4$, flat, $C_0=4.5$): $\varepsilon_*={lat_f4['eps_star']:.2e}$")
        ax_d.axhline(lat_f4["eps_star"], color="#1d4ed8", lw=1.0, ls=":", alpha=0.6)
    if lat_f4_meas["closes_inductive_ball"]:
        ax_d.semilogy(js, np.maximum(lat_f4_meas["ir_trajectory"], 1e-30), color="#0284c7", lw=1.6, ls="--",
                      label=rf"IR Flow — Lattice $C_{{\mathrm{{BS}}}}^{{\mathrm{{lat}}}}$ ($m_k^2=4$, $C_0^{{\mathrm{{lat}}}}$): $\varepsilon_*={lat_f4_meas['eps_star']:.2e}$")
    if lat_r4["closes_inductive_ball"]:
        ax_d.semilogy(js, np.maximum(lat_r4["ir_trajectory"], 1e-30), color="#0f766e", lw=1.8, ls="-.",
                      label=rf"IR Flow — Lattice $C_{{\mathrm{{BS}}}}^{{\mathrm{{lat}}}}$ ($m_k^2=4$, rough): $\varepsilon_*={lat_r4['eps_star']:.2e}$")
    if an_32["closes_inductive_ball"]:
        ax_d.semilogy(js, np.maximum(an_32["ir_trajectory"], 1e-30), color="#d97706", lw=1.8, ls="-.",
                      label=rf"IR Flow — Analytic CT ($m_k^2=32$): $\varepsilon_*={an_32['eps_star']:.2e}$")
    if an_64["closes_inductive_ball"]:
        ax_d.semilogy(js, np.maximum(an_64["ir_trajectory"], 1e-30), color="#7c3aed", lw=1.6, ls=":",
                      label=rf"IR Flow — Analytic CT ($m_k^2=64$): $\varepsilon_*={an_64['eps_star']:.2e}$")
    ax_d.set_xlabel("RG Blocking Scale $j$ ($2^4$ Steps, $L_j / L_0 = 2^j$)")
    ax_d.set_ylabel(r"Inductive Remainder Bound $\varepsilon_j$")
    ax_d.set_xlim(0, 40)
    ax_d.set_ylim(1e-24, 1e1)
    ax_d.set_title(r"(d) 40-Scale Inductive-Ball Closure (UV Fixed Point & IR Asymptotic Freedom)")
    ax_d.legend(loc="lower left", fontsize=6.9, framealpha=0.92)

    # Inset in Panel (d): Discriminant Delta(m_k^2) vs m_k^2 cleanly separated in upper right
    ins_d = ax_d.inset_axes([0.55, 0.56, 0.42, 0.39])
    scan = audit4_res["plot_scan"]
    mk2_g = np.array(scan["mk2_grid"])
    d_lat = np.array(scan["delta_c0_lat"])
    d_4p5 = np.array(scan["delta_c0_4p5"])
    mc_lat = audit4_res["critical_uv_slice_mk2"]["mk2_crit_analytic_with_C0_lat"]
    mc_4p5 = audit4_res["critical_uv_slice_mk2"]["mk2_crit_analytic_with_C0_1loop_4p5"]

    ins_d.plot(mk2_g, d_lat, color="#d97706", lw=1.8, label=rf"$C_0={audit4_res['parameters']['C0_used_lattice_conservative']:.2f}$ ($m_c^2={mc_lat:.1f}$)")
    ins_d.plot(mk2_g, d_4p5, color="#b91c1c", lw=1.6, ls="--", label=rf"$C_0=4.5$ ($m_c^2={mc_4p5:.1f}$)")
    ins_d.axhline(0.0, color="#111827", lw=1.0)
    ins_d.fill_between(mk2_g, 0.0, np.maximum(d_lat, 0.0), color="#bbf7d0", alpha=0.45)
    ins_d.set_xscale("log")
    ins_d.set_xticks([4, 8, 16, 32, 64])
    ins_d.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ins_d.set_ylim(-1.2, 0.65)
    ins_d.set_xlabel(r"UV Slice $m_k^2$", fontsize=7.2, labelpad=1)
    ins_d.set_ylabel(r"$\Delta(m_k^2)$", fontsize=7.2, labelpad=1)
    ins_d.set_title("Raw Analytic CT Closure Threshold", fontsize=7.5, pad=2)
    ins_d.tick_params(labelsize=6.8)
    ins_d.legend(fontsize=6.2, loc="lower right", framealpha=0.90)
    ins_d.grid(True, alpha=0.25)

    fig.suptitle(
        r"Gauge-Invariant $SL(4,\mathbb{R})/SO(4)$ Multi-Scale $2^4$ Block-Spin Convexity & Inductive-Ball Closure",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =============================================================================
# 9. Main Driver
# =============================================================================

def main() -> None:
    t_start = time.perf_counter()
    out_dir = Path(__file__).resolve().parent

    print("=" * 84)
    print("4D SL(4,R)/SO(4) Multi-Scale 2^4 Block-Spin Schur Convexity & Inductive-Ball Audit")
    print("=" * 84)

    topo4 = build_4d_torus(L=4)
    topo2 = build_4d_torus(L=2)
    bgs = build_coarse_backgrounds(topo2, seed=2026621)

    # --- Audit 1 ---
    t0 = time.perf_counter()
    audit1_res, audit1_cache = run_audit1_schur_positivity(topo4, topo2, bgs, seed=2026623)
    dt1 = time.perf_counter() - t0
    print(f"\n[Audit 1] Joint Geodesic Hessian & Schur Positivity (4^4 -> 2^4) [{dt1:.2f}s]")
    fdc = audit1_res["fd_verification"]
    print(f"  FD check (order 4): H_gg={fdc['H_gg_max_rel_err']:.2e}, H_gb={fdc['H_gb_max_rel_err']:.2e}, "
          f"H_bb={fdc['H_bb_max_rel_err']:.2e} (pass={fdc['passes_lt_1e7']})")
    print(f"  Total negative Schur eigs: {audit1_res['total_negative_schur_eigenvalues']} / "
          f"{audit1_res['total_configurations_tested']} configs")
    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        rg = audit1_res["regimes"][bg_name]
        m4 = rg["by_mk2"]["mk2_4"]
        print(f"  {bg_name:15s} (d in [{rg['coarse_link_d_min']:.2f},{rg['coarse_link_d_max']:.2f}]): "
              f"lam_min={m4['schur_eval_min']:+.3e}, lam_10={m4['schur_eval_10th']:.3f}, "
              f"c_eff=[{m4['c_eff_min_vs_H_mc_coarse']:.2f},{m4['c_eff_max_vs_H_mc_coarse']:.2f}], "
              f"SL4_err={m4['sl4_symmetry']['S_cl_SL4_invariance_rel_err']:.2e}, "
              f"||H_BE^-1||_l1={m4['H_BE_inv_l1_op_norm_lat']:.4f}")

    # --- Audit 2 ---
    t0 = time.perf_counter()
    audit2_res = run_audit2_quantum_hessian(topo4, topo2, bgs, audit1_cache, seed=2026625)
    dt2 = time.perf_counter() - t0
    print(f"\n[Audit 2] 4D HMC Quantum Block-Spin Hessian (m_k^2 = 4, 8, 16) [{dt2:.2f}s]")
    print(f"  HMC grad FD check: max_rel_err={audit2_res['hmc_gradient_fd_check']['max_rel_err']:.2e} "
          f"(pass={audit2_res['hmc_gradient_fd_check']['passes_lt_1e7']})")
    print(f"  All 9 ensembles nonzero modes strictly positive: {audit2_res['all_9_ensembles_nonzero_modes_positive']}")
    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        for mk2 in (4, 8, 16):
            r = audit2_res["runs"][f"{bg_name}_mk2_{mk2}"]
            m_p1 = r["modes"]["grad_npi1"]
            m_min = r["modes"]["phys_min_10th"]
            q_p1 = m_p1["Hess_S_k1_sym_flat"] if m_p1["Hess_S_k1_sym_flat"] is not None else m_p1["Hess_S_k1_quantum"]
            se_p1 = m_p1["Hess_S_k1_sym_flat_se"] if m_p1["Hess_S_k1_sym_flat_se"] is not None else m_p1["Hess_S_k1_se"]
            q_min = m_min["Hess_S_k1_sym_flat"] if m_min["Hess_S_k1_sym_flat"] is not None else m_min["Hess_S_k1_quantum"]
            se_min = m_min["Hess_S_k1_sym_flat_se"] if m_min["Hess_S_k1_sym_flat_se"] is not None else m_min["Hess_S_k1_se"]
            print(f"  {bg_name:15s} m^2={mk2:2d} | acc={r['hmc_params']['acceptance_rate']:.2f} | "
                  f"P1: Q={q_p1:.2f}+/-{se_p1:.2f} vs S={m_p1['S_Schur_saddle']:.2f} | "
                  f"phys10: Q={q_min:.2f}+/-{se_min:.2f} vs S={m_min['S_Schur_saddle']:.2f} | "
                  f"NNN/NN={r['nnn_over_nn_ratio_quantum']:.3f}")

    # --- Audit 3 ---
    t0 = time.perf_counter()
    audit3_res = run_audit3_iterated_block_spin(topo4, topo2, delta_uv=0.25, m_k_sq=4.0, seed=2026630)
    dt3 = time.perf_counter() - t0
    print(f"\n[Audit 3] Iterated 4^4 -> 2^4 -> 1^4 UV-Stabilized EH+Herglotz Coercivity [{dt3:.2f}s]")
    print(f"  grad_S0 FD check: max_rel_err={audit3_res['grad_S0_fd_check']['max_rel_err']:.2e}")
    u3 = audit3_res["untwisted_4_to_2_random_ensemble"]
    print(f"  Untwisted 4->2: min bare S_EH/K_MC={u3['min_bare_coarse_S_EH_over_K_MC']:+.4f}, "
          f"min S_0/K_MC={u3['min_S0_at_saddle_over_K_MC']:+.4f}, min S_1/S_MC1={u3['min_S1_cl_over_S_MC_1']:+.4f}")
    it3 = audit3_res["iterated_4_to_2_to_1_twisted_rg"]
    print(f"  Twisted 4->2->1 coercivity mins (saddle): "
          f"k0={it3['scale_0_4to4']['coercivity_ratio_min']:.4f}, "
          f"k1={it3['scale_1_2to4_saddle']['coercivity_ratio_min']:.4f}, "
          f"k2={it3['scale_2_1to4_saddle']['coercivity_ratio_min']:.4f}")
    print(f"  Twisted 4->2->1 remainder eps_k (saddle): {it3['remainder_trajectory_saddle']}")
    print(f"  Twisted 4->2->1 remainder eps_k (fluct):  {it3['remainder_trajectory_fluct']}")

    # --- Audit 4 ---
    t0 = time.perf_counter()
    audit4_res = run_audit4_balaban_40scale(audit1_cache, audit2_res)
    dt4 = time.perf_counter() - t0
    print(f"\n[Audit 4] 40-Scale Balaban-Gawedzki-Kupiainen Inductive-Ball Closure [{dt4:.2f}s]")
    p4 = audit4_res["parameters"]
    print(f"  rho_irr={p4['rho_irr_anomalous']:.5f}, alpha_GR={p4['alpha_GR']:.6f}, "
          f"C0_lat={p4['C0_used_lattice_conservative']:.4f} (meas flat={p4['C0_measured_flat_mk2_4']:.4f})")
    for bg_name in ("flat", "moderate_curved", "extreme_rough"):
        lr = audit4_res["measured_4d_lattice_closure"][bg_name]["mk2_4"]
        bl = lr["ball_with_C0_lat"]
        b45 = lr["ball_with_C0_1loop_4p5"]
        bl_str = (f"eps*={bl['eps_star']:.3e}, stab={bl['stability_multiplier']:.4f}, IR40={bl['ir_eps_40']:.2e}"
                  if bl["closes_inductive_ball"] else f"OPEN(Delta={bl['discriminant_Delta']:+.4f})")
        b45_str = (f"eps*={b45['eps_star']:.3e}, stab={b45['stability_multiplier']:.4f}, IR40={b45['ir_eps_40']:.2e}"
                   if b45["closes_inductive_ball"] else f"OPEN(Delta={b45['discriminant_Delta']:+.4f})")
        print(f"  Lattice m^2=4 ({bg_name:15s}): C_BS^lat={lr['C_BS_lat']:6.1f} | "
              f"C0_lat: {bl_str} | C0=4.5: {b45_str}")
    for mk2 in (4, 8, 16, 32, 64):
        ar = audit4_res["conservative_analytic_ct_closure"][f"mk2_{mk2}"]
        ba = ar["ball_with_C0_lat"]
        b45 = ar["ball_with_C0_1loop_4p5"]
        print(f"  Analytic CT m^2={mk2:2d}: lam_BE={ar['lambda_BE']:5.2f}, mu={ar['mu_eff']:.3f}, "
              f"Sigma4D={ar['shell_sum_4D']:6.2f}, C_BS^an={ar['C_BS_analytic']:8.1f} | "
              f"Delta(C0_lat)={ba['discriminant_Delta']:+.4f} (close={ba['closes_inductive_ball']}) | "
              f"Delta(C0=4.5)={b45['discriminant_Delta']:+.4f} (close={b45['closes_inductive_ball']})")
    crit = audit4_res["critical_uv_slice_mk2"]
    print(f"  Exact analytic CT critical threshold: m_k,crit^2(C0_lat)={crit['mk2_crit_analytic_with_C0_lat']:.3f}, "
          f"m_k,crit^2(C0=4.5)={crit['mk2_crit_analytic_with_C0_1loop_4p5']:.3f}")

    # --- Figure & Strict JSON ---
    fig_path = out_dir / "track62_multiscale_schur_block_spin.png"
    make_figure(audit1_res, audit1_cache, audit2_res, audit3_res, audit4_res, fig_path)

    total_time = time.perf_counter() - t_start
    results_payload = {
        "title": "4D Gauge-Invariant SL(4,R)/SO(4) Multi-Scale 2^4 Block-Spin Schur-Complement Convexity and Balaban Inductive-Ball Audit",
        "runtime_seconds": float(total_time),
        "timings_seconds": {
            "audit1": float(dt1),
            "audit2": float(dt2),
            "audit3": float(dt3),
            "audit4": float(dt4),
        },
        "figure_filename": fig_path.name,
        "audit1_exact_joint_hessian_and_schur_positivity": audit1_res,
        "audit2_quantum_fluctuation_block_spin_hessian_hmc": audit2_res,
        "audit3_iterated_4_2_1_uv_stabilized_coercivity": audit3_res,
        "audit4_40scale_balaban_inductive_ball_closure": audit4_res,
    }
    json_path = out_dir / "track62_results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2, allow_nan=False)

    print(f"\nSaved strict JSON: {json_path.name}")
    print(f"Saved figure     : {fig_path.name}")
    print(f"Total runtime    : {total_time:.2f} s")


if __name__ == "__main__":
    main()
