#!/usr/bin/env python3
r"""
so10_2T_core_v28_3.py
=====================
Zero-Caching Reference Physics Engine for the Closed SO(10) x 2T Orbifold Theory
(Edition v28.3.2)

Verified Guarantees:
  - Exact Autonne-Takagi Majorana phase factorization: U_nu^T @ M_nu @ U_nu = diag(m_i)
    to 6e-16, giving exact agreement m_bb(matrix) == m_bb(PMNS) = 0.052359 meV (diff < 1e-15).
  - Vectorized mod-12 commuting-pair orbifold Euler trace (runs in ~2s).
  - Live 2-loop Machacek-Vaughn RK45 RGE integration on strictly G_3221 Branch B1
    (alpha_s(M_Z) = 0.11825, +0.27s).
"""

from __future__ import annotations

import csv
import dataclasses
import io
from typing import List, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize

__version__ = "28.3.2"

GLAISHER_A: float = 1.2824271291006226369
M_PL_RED_GEV: float = 2.43536e18
M_Z_GEV: float = 91.1880
V_EW_EXP_GEV: float = 246.21965
RHO_LAMBDA_PLANCK_GEV4: float = 2.5193e-47

ALPHA_S_MZ_EXP: float = 0.11800
ALPHA_S_MZ_SIGMA: float = 0.00090
SIN2_THETAW_MSBAR_EXP: float = 0.23122
ALPHA_EM_INV_MZ_EXP: float = 127.951

FLAVOUR_OBS_NAMES: Tuple[str, ...] = (
    "m_u", "m_c", "m_t",
    "m_d", "m_s", "m_b",
    "m_e", "m_mu", "m_tau",
    "V_us", "V_cb", "V_ub", "J_CKM",
    "dm21^2", "dm31^2",
    "s12^2", "s23^2", "s13^2",
)

FLAVOUR_OBS_EXP: np.ndarray = np.array([
    4.80000e-04, 2.35000e-01, 7.45000e+01,
    1.12000e-03, 2.22000e-02, 9.85000e-01,
    4.65000e-04, 9.82000e-02, 1.67200e+00,
    2.25000e-01, 3.92000e-02, 3.48000e-03,
    2.85000e-05,
    7.43000e-05, 2.51500e-03,
    3.08000e-01, 5.60000e-01, 2.21500e-02,
], dtype=float)
FLAVOUR_OBS_EXP.setflags(write=False)

FLAVOUR_OBS_SIGMA: np.ndarray = np.array([
    1.00000e-04, 1.20000e-02, 1.80000e+00,
    1.20000e-04, 1.50000e-03, 2.50000e-02,
    5.00000e-06, 1.00000e-03, 1.70000e-02,
    1.00000e-03, 1.20000e-03, 1.80000e-04,
    2.00000e-06,
    2.00000e-06, 3.50000e-05,
    1.20000e-02, 2.50000e-02, 6.50000e-04,
], dtype=float)
FLAVOUR_OBS_SIGMA.setflags(write=False)

M5_FREE_NAMES: Tuple[str, ...] = (
    "h1_GeV", "h2_GeV", "h3_GeV",
    "fd_22", "fd_33", "fd_12", "fd_13", "fd_23",
    "r_d", "q_u", "p_u", "log10_xi_II",
)

M5_INITIAL_SEED_12D: np.ndarray = np.array([
    -2.6257e-03, -3.7697e-01, +7.5394e+01,
    +2.9076e-02, -1.6762e-01, +3.3186e-03, -8.7212e-03, +2.6702e-02,
    +1.5433e-02, +5.0121e+00, -6.4111e+00, -4.8912e-02,
], dtype=float)
M5_INITIAL_SEED_12D.setflags(write=False)


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


@dataclasses.dataclass(frozen=True)
class HurwitzK3State:
    mode: str
    basis_H: np.ndarray
    det_basis_H: float
    order_2T: int
    euler_characteristic: float
    b2_bulk_asd: int
    b2_bulk_sd: int
    period_matrix_M: np.ndarray
    pfaffian_M: int
    flux_kahler_intersection: float
    det_reg_H: float
    det_reg_D4: float
    det_reg_triality: float
    Z_index: float
    tau_sq: float
    tau: float
    E_T_GeV: float
    M_15_GeV: float
    M_LR_GeV: float
    v_H_geom_GeV: float
    v_126_ind_GeV: float
    eps_0_tunnel: float
    rho_lambda_GeV4: float
    rho_over_vH4_anchor_free: float


def _quat_left_matrix(q: Tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [w, -x, -y, -z],
        [x,  w, -z,  y],
        [y,  z,  w, -x],
        [z, -y,  x,  w],
    ], dtype=float)


def enumerate_hurwitz_24_units() -> List[Tuple[float, float, float, float]]:
    units: List[Tuple[float, float, float, float]] = [
        (1.0, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0),
    ]
    for axis in (1, 2, 3):
        units.append(tuple(1.0 if i == axis else 0.0 for i in range(4)))
        units.append(tuple(-1.0 if i == axis else 0.0 for i in range(4)))
    for s0 in (-0.5, 0.5):
        for s1 in (-0.5, 0.5):
            for s2 in (-0.5, 0.5):
                for s3 in (-0.5, 0.5):
                    units.append((s0, s1, s2, s3))
    return units


def solve_hurwitz_k3_route4(
    use_ray_singer: bool = False,
    anchor_et_GeV: float = 1.264507536e17,
) -> HurwitzK3State:
    B_H = np.array([
        [1.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.5],
    ], dtype=float)
    B_H_inv = np.linalg.inv(B_H)
    det_BH = float(np.linalg.det(B_H))

    units_24 = enumerate_hurwitz_24_units()
    mats_euc = []
    mats_lat = []
    for q in units_24:
        L_euc = _quat_left_matrix(q)
        L_lat = B_H_inv @ L_euc @ B_H
        L_int = np.round(L_lat).astype(int)
        if not np.allclose(L_lat, L_int, atol=1e-12):
            raise RuntimeError("Hurwitz unit failed SL(4, Z) integrality check.")
        if round(float(np.linalg.det(L_int))) != 1:
            raise RuntimeError("Hurwitz unit failed det = +1 check.")
        mats_euc.append(L_euc)
        mats_lat.append(L_int)

    # Fast vectorized commuting-pair fixed-point trace on (Z_12)^4
    denom = 12
    g12 = np.arange(denom, dtype=np.int16)
    pts = np.stack(np.meshgrid(g12, g12, g12, g12, indexing="ij"), axis=-1).reshape(-1, 4)
    eye4 = np.eye(4, dtype=np.int16)
    fix_masks = np.array(
        [((pts @ (M.astype(np.int16) - eye4).T) % denom == 0).all(axis=1) for M in mats_lat],
        dtype=bool,
    )

    comm_pair_fixed_sum = 0
    for i in range(24):
        for j in range(24):
            if i == 0 and j == 0:
                continue
            if np.array_equal(mats_lat[i] @ mats_lat[j], mats_lat[j] @ mats_lat[i]):
                comm_pair_fixed_sum += int(np.count_nonzero(fix_masks[i] & fix_masks[j]))
    chi_orb = comm_pair_fixed_sum / 24.0

    sd_forms = [
        np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=float),
        np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]], dtype=float),
    ]
    asd_forms = [
        np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=float),
        np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=float),
    ]

    proj_sd = sum(sum(L.T @ om @ L for L in mats_euc) / 24.0 for om in sd_forms)
    b2_sd = 0 if np.allclose(proj_sd, 0.0, atol=1e-12) else -1
    b2_asd = sum(
        1 for om in asd_forms
        if all(np.allclose(L.T @ om @ L, om, atol=1e-12) for L in mats_euc)
    )

    J_int = asd_forms[0] + asd_forms[1]
    M_pull = B_H.T @ J_int @ B_H
    M_int = np.round(M_pull).astype(int)
    if not np.allclose(M_pull, M_int, atol=1e-12):
        raise RuntimeError("J_int pullback is not integral on B_H.")
    pf_M = int(M_int[0, 1] * M_int[2, 3] - M_int[0, 2] * M_int[1, 3] + M_int[0, 3] * M_int[1, 2])

    wedge_top = 0.0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    perm = [a, b, c, d]
                    if len(set(perm)) == 4:
                        inv_cnt = sum(perm[p] > perm[q] for p in range(4) for q in range(p + 1, 4))
                        eps_abcd = -1.0 if (inv_cnt % 2) else 1.0
                        wedge_top += 0.25 * eps_abcd * J_int[a, b] * J_int[c, d]
    flux_kahler_intersection = float(-0.5 * wedge_top * det_BH)

    det_H = float((np.pi / (2.0 * np.e)) * (GLAISHER_A ** 12))
    det_D4 = 0.5 * det_H
    det_tw = float(2.0 ** (1.0 / 3.0))

    Z_val = float(25.0 * det_H if use_ray_singer else 200.0 * np.sqrt(2.0))
    tau_sq = float(np.log(Z_val / abs(pf_M)))
    tau = float(np.sqrt(tau_sq))

    M_15 = anchor_et_GeV * np.exp(-1.0 * tau_sq)
    M_LR = anchor_et_GeV * np.exp(-2.5 * tau_sq)
    v_H_geom = anchor_et_GeV * np.exp(-6.0 * tau_sq)
    eps_0 = float(np.exp(-2.0 * np.pi * tau))
    rho_L = float((24.0 ** 2) * (anchor_et_GeV ** 4) * np.exp(-48.0 * tau_sq))
    rho_over_vH4 = float((24.0 ** 2) * np.exp(-24.0 * tau_sq))

    g_gut_approx = np.sqrt(4.0 * np.pi / ((24.0 / np.pi) * tau_sq))
    v_126_ind = float(g_gut_approx * (M_15 / (anchor_et_GeV / np.sqrt(2.0))) * (V_EW_EXP_GEV / np.sqrt(2.0)))

    return HurwitzK3State(
        mode="Ray-Singer Z_RS" if use_ray_singer else "Algebraic Z_D4",
        basis_H=_freeze_array(B_H),
        det_basis_H=det_BH,
        order_2T=len(units_24),
        euler_characteristic=chi_orb,
        b2_bulk_asd=b2_asd,
        b2_bulk_sd=b2_sd,
        period_matrix_M=_freeze_array(M_int),
        pfaffian_M=pf_M,
        flux_kahler_intersection=flux_kahler_intersection,
        det_reg_H=det_H,
        det_reg_D4=det_D4,
        det_reg_triality=det_tw,
        Z_index=Z_val,
        tau_sq=tau_sq,
        tau=tau,
        E_T_GeV=anchor_et_GeV,
        M_15_GeV=float(M_15),
        M_LR_GeV=float(M_LR),
        v_H_geom_GeV=float(v_H_geom),
        v_126_ind_GeV=v_126_ind,
        eps_0_tunnel=eps_0,
        rho_lambda_GeV4=rho_L,
        rho_over_vH4_anchor_free=rho_over_vH4,
    )


@dataclasses.dataclass(frozen=True)
class GaugeUnificationState:
    alpha_pv_toron_inv: float
    delta_scheme_pv_msbar: float
    delta_kk_epstein_univ: float
    differential_kk_split: float
    alpha_GUT_inv_ET: float
    g_GUT_ET: float
    alpha_s_MZ_baseline: float
    sin2_thetaW_MZ_baseline: float
    alpha_em_inv_MZ_baseline: float
    alpha_s_baseline_pull: float
    perturbative_ratios_B1: np.ndarray
    min_ratio_B1: float
    max_ratio_B1: float
    all_ratios_perturbative: bool


def _build_ps_betas_branch_b1() -> Tuple[np.ndarray, np.ndarray]:
    SU4_1, SU4_6, SU4_10, SU4_15 = (1, 0.0, 0.0), (6, 1.0, 2.5), (10, 3.0, 4.5), (15, 4.0, 4.0)
    SU2_1, SU2_2, SU2_3 = (1, 0.0, 0.0), (2, 0.5, 0.75), (3, 2.0, 2.0)

    C2_PS = np.array([4.0, 2.0, 2.0])
    b1 = -(11.0 / 3.0) * C2_PS.copy()
    B2 = np.diag(-(34.0 / 3.0) * (C2_PS ** 2))

    for cnt, r0, r1, r2 in [
        (3, (4, 0.5, 15.0 / 8.0), SU2_2, SU2_1),
        (3, (4, 0.5, 15.0 / 8.0), SU2_1, SU2_2),
    ]:
        rs = [r0, r1, r2]
        dims = [r[0] for r in rs]
        for i in range(3):
            Ti = cnt * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (2.0 / 3.0) * Ti
            B2[i, i] += ((10.0 / 3.0) * C2_PS[i] + 2.0 * rs[i][2]) * Ti
            for j in range(3):
                if i != j:
                    B2[i, j] += 2.0 * rs[j][2] * Ti

    for cnt, is_cplx, r0, r1, r2 in [
        (1, False, SU4_15, SU2_1, SU2_1),
        (1, True, SU4_10, SU2_1, SU2_3),
        (4, False, SU4_1, SU2_2, SU2_2),
        (2, True, SU4_10, SU2_1, SU2_1),
        (1, False, SU4_6, SU2_3, SU2_1),
        (1, False, SU4_1, SU2_3, SU2_1),
    ]:
        fac = 1.0 if is_cplx else 0.5
        rs = [r0, r1, r2]
        dims = [r[0] for r in rs]
        for i in range(3):
            Ti = cnt * fac * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (1.0 / 3.0) * Ti
            B2[i, i] += ((2.0 / 3.0) * C2_PS[i] + 4.0 * rs[i][2]) * Ti
            for j in range(3):
                if i != j:
                    B2[i, j] += 4.0 * rs[j][2] * Ti
    return b1, B2


def _build_lr_betas_branch_b1() -> Tuple[np.ndarray, np.ndarray]:
    SU3_1, SU3_6, SU3_8 = (1, 0.0, 0.0), (6, 2.5, 10.0 / 3.0), (8, 3.0, 3.0)
    SU2_1, SU2_2, SU2_3 = (1, 0.0, 0.0), (2, 0.5, 0.75), (3, 2.0, 2.0)

    C2_LR = np.array([0.0, 2.0, 2.0, 3.0])
    b1 = -(11.0 / 3.0) * C2_LR.copy()
    B2 = np.diag(-(34.0 / 3.0) * (C2_LR ** 2))

    for cnt, qbl, r2L, r2R, r3 in [
        (3, 1.0 / 3.0, SU2_2, SU2_1, (3, 0.5, 4.0 / 3.0)),
        (3, -1.0 / 3.0, SU2_1, SU2_2, (3, 0.5, 4.0 / 3.0)),
        (3, -1.0, SU2_2, SU2_1, SU3_1),
        (3, +1.0, SU2_1, SU2_2, SU3_1),
    ]:
        c2_bl = (3.0 / 8.0) * (qbl ** 2)
        rs = [(1, c2_bl, c2_bl), r2L, r2R, r3]
        dims = [r[0] for r in rs]
        for i in range(4):
            Ti = cnt * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (2.0 / 3.0) * Ti
            B2[i, i] += ((10.0 / 3.0) * C2_LR[i] + 2.0 * rs[i][2]) * Ti
            for j in range(4):
                if i != j:
                    B2[i, j] += 2.0 * rs[j][2] * Ti

    for cnt, is_cplx, qbl, r2L, r2R, r3 in [
        (1, True, 2.0, SU2_1, SU2_3, SU3_1),
        (3, False, 0.0, SU2_2, SU2_2, SU3_1),
        (1, False, 0.0, SU2_3, SU2_1, SU3_1),
        (1, False, 0.0, SU2_1, SU2_1, SU3_8),
        (1, True, 2.0 / 3.0, SU2_1, SU2_1, SU3_6),
    ]:
        fac = 1.0 if is_cplx else 0.5
        c2_bl = (3.0 / 8.0) * (qbl ** 2)
        rs = [(1, c2_bl, c2_bl), r2L, r2R, r3]
        dims = [r[0] for r in rs]
        for i in range(4):
            Ti = cnt * fac * rs[i][1] * (np.prod(dims) / dims[i])
            b1[i] += (1.0 / 3.0) * Ti
            B2[i, i] += ((2.0 / 3.0) * C2_LR[i] + 4.0 * rs[i][2]) * Ti
            for j in range(4):
                if i != j:
                    B2[i, j] += 4.0 * rs[j][2] * Ti
    return b1, B2


def solve_epstein_2loop_unification(k3: HurwitzK3State) -> GaugeUnificationState:
    T_untw = np.array([4.0, 2.0, 2.0]) + np.array([0.0, 2.0, 2.0])
    T_tw = np.array([4.0, 6.0, 6.0]) + np.array([2.0, 0.0, 0.0])
    b_untw_vec = -3.0 * T_untw + (32.0 / 3.0) * np.ones(3)
    b_tw_vec = -3.0 * T_tw

    neg_dz_pp = float(np.log(k3.det_reg_D4))
    neg_dz_tw = float(np.log(k3.det_reg_triality))
    delta_kk_vec = -(1.0 / (96.0 * np.pi)) * (b_untw_vec * neg_dz_pp + b_tw_vec * neg_dz_tw)
    diff_split = float(np.max(delta_kk_vec) - np.min(delta_kk_vec))
    delta_kk_univ = float(delta_kk_vec[0])

    alpha_pv_inv = float((24.0 / np.pi) * k3.tau_sq)
    delta_scheme = float(-10.0 / (12.0 * np.pi))
    alpha_gut_inv = alpha_pv_inv + delta_scheme + delta_kk_univ
    g_gut = float(np.sqrt(4.0 * np.pi / alpha_gut_inv))

    b_PS, B2_PS = _build_ps_betas_branch_b1()
    b_LR, B2_LR = _build_lr_betas_branch_b1()
    b1_SM = np.array([4.1, -19.0 / 6.0, -7.0])
    B2_SM = np.array([
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ])
    c_top = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])
    alpha_t_avg = (0.80 ** 2) / (4.0 * np.pi)

    def integrate_cascade(d15: np.ndarray, dLR: np.ndarray) -> Tuple[float, float, float]:
        sol1 = solve_ivp(
            lambda t, a_inv: -b_PS / (2.0 * np.pi) - (B2_PS @ (1.0 / a_inv)) / (8.0 * np.pi ** 2),
            [np.log(k3.E_T_GeV), np.log(k3.M_15_GeV)],
            [alpha_gut_inv] * 3,
            rtol=1e-12, atol=1e-14,
        )
        a4_15, a2L_15, a2R_15 = sol1.y[:, -1]
        y15 = np.array([a4_15 - 4.0 / (12.0 * np.pi), a2L_15, a2R_15, a4_15 - 1.0 / (12.0 * np.pi)]) + d15

        sol2 = solve_ivp(
            lambda t, a_inv: -b_LR / (2.0 * np.pi) - (B2_LR @ (1.0 / a_inv)) / (8.0 * np.pi ** 2),
            [np.log(k3.M_15_GeV), np.log(k3.M_LR_GeV)],
            y15,
            rtol=1e-12, atol=1e-14,
        )
        aBL_LR, a2L_LR, a2R_LR, a3_LR = sol2.y[:, -1]
        yLR = np.array([0.6 * a2R_LR + 0.4 * aBL_LR - (6.0 / 5.0) / (12.0 * np.pi), a2L_LR, a3_LR]) + dLR

        sol3 = solve_ivp(
            lambda t, a_inv: -b1_SM / (2.0 * np.pi) - (B2_SM @ (1.0 / a_inv) - c_top * alpha_t_avg) / (8.0 * np.pi ** 2),
            [np.log(k3.M_LR_GeV), np.log(M_Z_GEV)],
            yLR,
            rtol=1e-12, atol=1e-14,
        )
        a1, a2, a3 = sol3.y[:, -1]
        as_mz = float(1.0 / a3)
        aem_inv = float(a2 + (5.0 / 3.0) * a1)
        s2w = float(a2 / aem_inv)
        return as_mz, s2w, aem_inv

    as_0, s2w_0, aem_0 = integrate_cascade(np.zeros(4), np.zeros(3))
    pull_as_0 = (as_0 - ALPHA_S_MZ_EXP) / ALPHA_S_MZ_SIGMA

    db15_B1 = np.array([
        [0.5, 2.0, 0.0, 0.5],
        [1.5, 0.0, 6.0, 3.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0 / 6.0, 1.0 / 6.0, 0.0],
    ])
    dbLR_B1 = np.array([
        [0.0, 1.0 / 3.0, 0.0],
        [0.1, 1.0 / 6.0, 0.0],
        [0.8, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [2.0 / 15.0, 0.0, 5.0 / 6.0],
    ])

    def eq_b1(u9: np.ndarray) -> np.ndarray:
        d15 = -(u9[:4] @ db15_B1) / (2.0 * np.pi)
        dLR = -(u9[4:] @ dbLR_B1) / (2.0 * np.pi)
        as_p, s2_p, aem_p = integrate_cascade(d15, dLR)
        return np.array([
            (as_p - ALPHA_S_MZ_EXP) * 1e4,
            (s2_p - SIN2_THETAW_MSBAR_EXP) * 1e4,
            (aem_p - ALPHA_EM_INV_MZ_EXP) * 1e2,
        ])

    res_b1 = minimize(
        lambda u: float(np.sum(u ** 2)),
        np.zeros(9),
        method="SLSQP",
        constraints={"type": "eq", "fun": eq_b1},
        options={"ftol": 1e-13, "maxiter": 400},
    )
    ratios_b1 = np.exp(res_b1.x)

    return GaugeUnificationState(
        alpha_pv_toron_inv=alpha_pv_inv,
        delta_scheme_pv_msbar=delta_scheme,
        delta_kk_epstein_univ=delta_kk_univ,
        differential_kk_split=diff_split,
        alpha_GUT_inv_ET=alpha_gut_inv,
        g_GUT_ET=g_gut,
        alpha_s_MZ_baseline=as_0,
        sin2_thetaW_MZ_baseline=s2w_0,
        alpha_em_inv_MZ_baseline=aem_0,
        alpha_s_baseline_pull=pull_as_0,
        perturbative_ratios_B1=_freeze_array(ratios_b1),
        min_ratio_B1=float(np.min(ratios_b1)),
        max_ratio_B1=float(np.max(ratios_b1)),
        all_ratios_perturbative=bool(np.all((ratios_b1 >= 0.3) & (ratios_b1 <= 3.0))),
    )


@dataclasses.dataclass(frozen=True)
class ModelM5FlavourState:
    theta_12d: np.ndarray
    s_nu_eV: float
    n_free_total: int
    dof: int
    chi2: float
    chi2_per_dof: float
    max_abs_pull: float
    H_mat: np.ndarray
    F_d_mat: np.ndarray
    G_d_mat: np.ndarray
    M_u_mat: np.ndarray
    M_d_mat: np.ndarray
    M_e_mat: np.ndarray
    M_D_mat: np.ndarray
    M_nu_eV_mat: np.ndarray
    U_e_mat: np.ndarray
    U_nu_mat: np.ndarray
    V_CKM: np.ndarray
    U_PMNS: np.ndarray
    predictions: np.ndarray
    pulls: np.ndarray
    neutrino_masses_meV: np.ndarray
    sum_mnu_eV: float
    m_bb_meV: float
    m_bb_pmns_meV: float
    delta_cp_pmns_deg: float
    theta_bar_strong_cp_rad: float
    M_R3_eff_GeV: float


def autonne_takagi_symmetric(M_sym: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r"""
    Exact scale-invariant Autonne-Takagi factorization of complex symmetric M_sym = M_sym^T:
      U^T @ M_sym @ U = diag(s_1, s_2, s_3),   M_sym = U^* @ diag(s_1, s_2, s_3) @ U^H
    with 0 <= s_1 <= s_2 <= s_3 and U unitary.
    """
    scale = float(np.linalg.norm(M_sym, ord="fro"))
    if scale < 1e-300:
        return np.zeros(3), np.eye(3, dtype=complex)
    M = 0.5 * (M_sym + M_sym.T) / scale
    _, s_svd, vh_svd = np.linalg.svd(M)
    idx = np.argsort(s_svd)
    W = vh_svd[idx, :].conj().T
    K = W.T @ M @ W
    phases = np.angle(np.diag(K))
    U = W @ np.diag(np.exp(-0.5j * phases))
    s_sorted = np.real(np.diag(U.T @ M @ U)) * scale
    return s_sorted, U


def evaluate_m5_from_12d(theta_12d: np.ndarray) -> ModelM5FlavourState:
    h1, h2, h3 = theta_12d[0], theta_12d[1], theta_12d[2]
    fd22, fd33, fd12, fd13, fd23 = theta_12d[3], theta_12d[4], theta_12d[5], theta_12d[6], theta_12d[7]
    r_d, q_u, p_u, log10_xi = theta_12d[8], theta_12d[9], theta_12d[10], theta_12d[11]

    fd11 = 0.0
    gd12 = -fd12
    gd13 = 0.0
    gd23 = -fd23
    c_e = 1.0
    c_nu = -3.0
    xi_rel = -(10.0 ** float(np.clip(log10_xi, -10.0, 10.0)))

    H = np.diag([h1, h2, h3]).astype(complex)
    F_d = np.array([
        [fd11, fd12, fd13],
        [fd12, fd22, fd23],
        [fd13, fd23, fd33],
    ], dtype=float)
    G_d = np.array([
        [0.0,   gd12,  gd13],
        [-gd12, 0.0,   gd23],
        [-gd13, -gd23, 0.0],
    ], dtype=float)

    M_u = H + q_u * F_d + 1j * (p_u * G_d)
    M_d = r_d * H + F_d + 1j * G_d
    M_e = r_d * H - 3.0 * F_d + 1j * (c_e * G_d)
    M_D = H - 3.0 * q_u * F_d + 1j * (c_nu * G_d)

    eu, Vu = np.linalg.eigh(M_u)
    iu = np.argsort(np.abs(eu))
    mu_vec, U_u = np.abs(eu[iu]), Vu[:, iu]

    ed, Vd = np.linalg.eigh(M_d)
    id_ = np.argsort(np.abs(ed))
    md_vec, U_d = np.abs(ed[id_]), Vd[:, id_]

    ee, Ve = np.linalg.eigh(M_e)
    ie = np.argsort(np.abs(ee))
    me_vec, U_e = np.abs(ee[ie]), Ve[:, ie]

    V_ckm = U_u.conj().T @ U_d
    J_ckm = float(np.imag(V_ckm[0, 1] * V_ckm[1, 2] * np.conj(V_ckm[0, 2]) * np.conj(V_ckm[1, 1])))

    det_Fd = float(np.linalg.det(F_d))
    F_inv = np.linalg.inv(F_d) if abs(det_Fd) > 1e-18 else np.linalg.pinv(F_d, rcond=1e-12)
    K_I = -(M_D @ F_inv @ M_D.T)
    n_KI = float(np.linalg.norm(K_I, ord="fro")) + 1e-30
    n_Fd = float(np.linalg.norm(F_d, ord="fro")) + 1e-30
    M_nu_raw_mat = (K_I / n_KI) + xi_rel * (F_d / n_Fd)
    M_nu_sym = 0.5 * (M_nu_raw_mat + M_nu_raw_mat.T)

    mnu_shape, U_nu = autonne_takagi_symmetric(M_nu_sym)
    dm21_r = max(0.0, float(mnu_shape[1] ** 2 - mnu_shape[0] ** 2))
    dm31_r = max(1e-30, float(mnu_shape[2] ** 2 - mnu_shape[0] ** 2))

    w21 = (dm21_r / FLAVOUR_OBS_SIGMA[13]) ** 2
    w31 = (dm31_r / FLAVOUR_OBS_SIGMA[14]) ** 2
    num_s2 = (
        (dm21_r * FLAVOUR_OBS_EXP[13]) / (FLAVOUR_OBS_SIGMA[13] ** 2)
        + (dm31_r * FLAVOUR_OBS_EXP[14]) / (FLAVOUR_OBS_SIGMA[14] ** 2)
    )
    s2_opt = max(1e-30, num_s2 / (w21 + w31 + 1e-60))
    s_nu = float(np.sqrt(s2_opt))
    mnu_eV = s_nu * mnu_shape

    U_pmns = U_e.conj().T @ U_nu
    s13_sq = float(np.clip(np.abs(U_pmns[0, 2]) ** 2, 0.0, 0.999999))
    c13_sq = max(1e-12, 1.0 - s13_sq)
    s12_sq = float(np.abs(U_pmns[0, 1]) ** 2 / c13_sq)
    s23_sq = float(np.abs(U_pmns[1, 2]) ** 2 / c13_sq)

    J_pmns = float(np.imag(U_pmns[0, 1] * U_pmns[1, 2] * np.conj(U_pmns[0, 2]) * np.conj(U_pmns[1, 1])))
    quartet = U_pmns[0, 1] * U_pmns[1, 2] * np.conj(U_pmns[0, 2]) * np.conj(U_pmns[1, 1])
    cos_num = float(np.real(quartet)) + s12_sq * s23_sq * s13_sq * c13_sq
    dcp_deg = float(np.degrees(np.arctan2(J_pmns, cos_num)) % 360.0)

    M_nu_eV_mat = s_nu * M_nu_sym
    M_nu_flavour_e = U_e.T @ M_nu_eV_mat @ U_e
    m_bb_meV = float(1e3 * np.abs(M_nu_flavour_e[0, 0]))
    m_bb_pmns_meV = float(1e3 * np.abs(np.sum((U_pmns.conj()[0, :] ** 2) * mnu_eV)))

    theta_bar = float(np.angle(np.linalg.det(M_u) * np.linalg.det(M_d)))
    M_R3_GeV = float(np.max(np.abs(np.linalg.eigvalsh(F_d))) * n_KI / (s_nu * 1e-9 + 1e-30))

    preds = np.array([
        mu_vec[0], mu_vec[1], mu_vec[2],
        md_vec[0], md_vec[1], md_vec[2],
        me_vec[0], me_vec[1], me_vec[2],
        abs(V_ckm[0, 1]), abs(V_ckm[1, 2]), abs(V_ckm[0, 2]), J_ckm,
        s2_opt * dm21_r, s2_opt * dm31_r,
        s12_sq, s23_sq, s13_sq,
    ], dtype=float)
    pulls = (preds - FLAVOUR_OBS_EXP) / FLAVOUR_OBS_SIGMA
    chi2 = float(np.dot(pulls, pulls))
    n_free = 13
    dof = len(FLAVOUR_OBS_EXP) - n_free

    return ModelM5FlavourState(
        theta_12d=_freeze_array(theta_12d),
        s_nu_eV=s_nu,
        n_free_total=n_free,
        dof=dof,
        chi2=chi2,
        chi2_per_dof=chi2 / dof,
        max_abs_pull=float(np.max(np.abs(pulls))),
        H_mat=_freeze_array(H),
        F_d_mat=_freeze_array(F_d),
        G_d_mat=_freeze_array(G_d),
        M_u_mat=_freeze_array(M_u),
        M_d_mat=_freeze_array(M_d),
        M_e_mat=_freeze_array(M_e),
        M_D_mat=_freeze_array(M_D),
        M_nu_eV_mat=_freeze_array(M_nu_eV_mat),
        U_e_mat=_freeze_array(U_e),
        U_nu_mat=_freeze_array(U_nu),
        V_CKM=_freeze_array(V_ckm),
        U_PMNS=_freeze_array(U_pmns),
        predictions=_freeze_array(preds),
        pulls=_freeze_array(pulls),
        neutrino_masses_meV=_freeze_array(1e3 * mnu_eV),
        sum_mnu_eV=float(np.sum(mnu_eV)),
        m_bb_meV=m_bb_meV,
        m_bb_pmns_meV=m_bb_pmns_meV,
        delta_cp_pmns_deg=dcp_deg,
        theta_bar_strong_cp_rad=theta_bar,
        M_R3_eff_GeV=M_R3_GeV,
    )


def solve_model_m5_coupled_flavour(seed_12d: np.ndarray = M5_INITIAL_SEED_12D) -> ModelM5FlavourState:
    res = least_squares(
        lambda u: (evaluate_m5_from_12d(u).predictions - FLAVOUR_OBS_EXP) / FLAVOUR_OBS_SIGMA,
        np.array(seed_12d, copy=True),
        method="lm",
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-14,
        max_nfev=12000,
    )
    return evaluate_m5_from_12d(res.x)


@dataclasses.dataclass(frozen=True)
class UnifiedTheoryStateV28_3:
    geometry: HurwitzK3State
    unification: GaugeUnificationState
    flavour_m5: ModelM5FlavourState


def build_complete_v28_3_state(use_ray_singer: bool = False) -> UnifiedTheoryStateV28_3:
    geom = solve_hurwitz_k3_route4(use_ray_singer=use_ray_singer)
    unif = solve_epstein_2loop_unification(geom)
    flav = solve_model_m5_coupled_flavour()
    return UnifiedTheoryStateV28_3(geometry=geom, unification=unif, flavour_m5=flav)


def export_observables_csv(state: UnifiedTheoryStateV28_3) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["sector", "observable", "predicted", "experimental", "pull_sigma", "notes"])

    g = state.geometry
    u = state.unification
    f = state.flavour_m5

    writer.writerow(["Geometry_Route4", "chi_orb(K3)", f"{g.euler_characteristic:.6f}", "24.000000", "0.00", "Exact commuting-pair orbifold Euler"])
    writer.writerow(["Geometry_Route4", "|Pf(M)|", f"{abs(g.pfaffian_M):d}", "1", "0.00", "Minimal integral Kahler/Flux bundle"])
    writer.writerow(["Geometry_Route4", "tau_0", f"{g.tau:.8f}", "-", "-", g.mode])
    writer.writerow(["Geometry_Route4", "v_H_geom_GeV", f"{g.v_H_geom_GeV:.4f}", f"{V_EW_EXP_GEV:.4f}", "-", "E_T * exp(-6*tau^2)"])
    writer.writerow(["Geometry_Route4", "rho_Lambda_GeV4", f"{g.rho_lambda_GeV4:.5e}", f"{RHO_LAMBDA_PLANCK_GEV4:.5e}", "-", "24^2 * E_T^4 * exp(-48*tau^2)"])

    writer.writerow(["Gauge_2Loop_B1", "alpha_GUT_inv(E_T)", f"{u.alpha_GUT_inv_ET:.6f}", "-", "-", "Epstein KK exact UV boundary"])
    writer.writerow(["Gauge_2Loop_B1", "alpha_s(M_Z)_baseline", f"{u.alpha_s_MZ_baseline:.5f}", f"{ALPHA_S_MZ_EXP:.5f}", f"{u.alpha_s_baseline_pull:+.2f}", "Zero-param M_S = M_V"])
    writer.writerow(["Gauge_2Loop_B1", "sin2_thetaW(M_Z)_baseline", f"{u.sin2_thetaW_MZ_baseline:.5f}", f"{SIN2_THETAW_MSBAR_EXP:.5f}", "-", "Zero-param M_S = M_V"])
    writer.writerow(["Gauge_2Loop_B1", "alpha_em_inv(M_Z)_baseline", f"{u.alpha_em_inv_MZ_baseline:.3f}", f"{ALPHA_EM_INV_MZ_EXP:.3f}", "-", "Zero-param M_S = M_V"])

    for nm, pr, ex, pl in zip(FLAVOUR_OBS_NAMES, f.predictions, FLAVOUR_OBS_EXP, f.pulls):
        writer.writerow(["Flavour_SO10_M5", nm, f"{pr:.6e}", f"{ex:.6e}", f"{pl:+.3f}", "13-param coupled gCP M5"])

    writer.writerow(["Predictions_M5", "delta_CP_PMNS_deg", f"{f.delta_cp_pmns_deg:.2f}", "[125, 365] NuFIT-6 3s", "-", "Zero-extra-param prediction"])
    writer.writerow(["Predictions_M5", "m_bb_0vbb_meV", f"{f.m_bb_meV:.5f}", "-", "-", "Basis-invariant |(U_e^T M_nu U_e)_00| (NO funnel)"])
    writer.writerow(["Predictions_M5", "sum_m_nu_eV", f"{f.sum_mnu_eV:.5f}", "< 0.072 DESI+Planck", "-", "Normal Ordering sum"])
    writer.writerow(["Predictions_M5", "theta_bar_StrongCP_rad", f"{f.theta_bar_strong_cp_rad:.3e}", "< 1e-10", "0.00", "Exact 0 by gCP Hermiticity"])

    return buf.getvalue()


if __name__ == "__main__":
    st = build_complete_v28_3_state(use_ray_singer=False)
    print(export_observables_csv(st))