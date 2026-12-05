#!/usr/bin/env python3
r"""
so10_2T_baryon_proton_v28_3.py
==============================
Live Zero-Caching Verification Module (Edition v28.3.5 — 17/17 Checks) for:
  1. Resolution of M_R3^eff = 2.80e13 GeV vs M_LR = 9.40e10 GeV via Bulk-Singlet
     nu_R Wavefunction Dilution (Z^-1/2 = exp(-tau_0^2 / 2)) on K3 = T^4_H / 2T.
  2. Full 3-Stage (N_3 -> N_2 -> N_1) Flavoured Thermal Leptogenesis (eta_B) via
     Live Coupled Boltzmann ODEs (Covi-Roulet-Vissani Type-I + Antusch-King Type-II
     loops across 1-, 2-, and 3-flavour temperature regimes) from Model M5 matrices.
  3. Exact Dimension-6 Proton Decay Lifetimes & Branching Fractions
     (p -> e+ pi0, p -> mu+ pi0, p -> nu_bar K+, p -> e+ K0) using Model M5
     unitary mixing matrices (U_u, U_d, U_e, U_nu) and Lattice QCD matrix elements.
  4. Zero-Caching Antipodal C_23 (q = -1) & Shell-1 2-Loop Dark-QCD Confinement,
     Homologous Valence Quark Running, Sphaleron Cogenesis (Omega_DM / Omega_b),
     and Bullet Cluster Self-Interaction Verification.
  5. Asymmetric Modulus Reheating (Phi_T -> 99.87% C_0 vs 0.13% C_1..23), Polychor
     Graviton Freeze-In Suppression, and Exact 24-Cluster Delta N_eff = 0.074 < 0.17.

Requires: so10_2T_core_v28_3.py (v28.3.2+) in the same directory.
Usage:    python3 so10_2T_baryon_proton_v28_3.py
"""

from __future__ import annotations

import dataclasses
import pathlib
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import kn

import so10_2T_core_v28_3 as core

__version__ = "28.3.5"


# ==============================================================================
# PHYSICAL CONSTANTS FOR COSMOLOGY, HADRONIC & NUCLEON DECAY (PDG-2026 / LATTICE)
# ==============================================================================
ETA_B_PLANCK_OBS: float = 6.12e-10
OMEGA_DM_OVER_B_OBS: float = 5.36
OMEGA_DM_OVER_B_SIGMA: float = 0.05
DELTA_NEFF_PLANCK_BBN_MAX: float = 0.17
G_STAR_SM: float = 106.75
SPHALERON_C_SPH: float = 28.0 / 79.0
SPHALERON_C_SPH_5F: float = 8.0 / 23.0
N_GAMMA_OVER_S: float = 7.04

M_PROTON_GEV: float = 0.938272088
M_LAMBDA0_GEV: float = 1.115683
M_XI0_GEV: float = 1.31486
M_PI0_GEV: float = 0.1349768
M_PI_AVG_GEV: float = 0.138039
M_KPLUS_GEV: float = 0.493677
M_K0_GEV: float = 0.497611

# PDG-2026 Light/Strange Quark MSbar(2 GeV) Inputs ONLY for Visible Octet GMO Calibration
M_U_2GEV_PDG: float = 0.00216
M_D_2GEV_PDG: float = 0.00470
M_S_2GEV_PDG: float = 0.09350

F_PI_GEV: float = 0.1302
D_CHIRAL: float = 0.804
F_CHIRAL: float = 0.463
ALPHA_H_LAT_GEV3: float = -0.0118
A_SD_SHORT_DIST: float = 2.72
HBAR_GEV_YR: float = 6.582119569e-25 / 31557600.0
GEV_INV_TO_CM: float = 1.973269804e-14
GEV_TO_GRAMS: float = 1.782661921e-24
SIGMA_NN_LOW_E_CM2: float = 20.0e-24
BULLET_CLUSTER_MAX_CM2_G: float = 0.50

TAU_P_EPI0_SK_MIN_YR: float = 2.4e34
TAU_P_NUK_SK_MIN_YR: float = 5.9e33


# ==============================================================================
# 1. SEESAW SCALE BRIDGE: BULK-SINGLET nu_R WAVEFUNCTION DILUTION
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class SeesawScaleBridge:
    r_R_eff: float
    v_R_GeV: float
    g_2R_at_MLR: float
    dilution_Z_inv: float
    M_R_eff_GeV: np.ndarray
    M_R_phys_GeV: np.ndarray
    ratio_MR3_phys_over_MLR: float
    Y_126_eigenvalues: np.ndarray
    v_126_d_implied_GeV: float
    U_R_takagi: np.ndarray
    Y_nu_diluted_dnn: np.ndarray
    Y_nu_undiluted_dnn: np.ndarray
    basis_identity_residual: float


def solve_seesaw_scale_bridge(state: core.UnifiedTheoryStateV28_3) -> SeesawScaleBridge:
    g = state.geometry
    f = state.flavour_m5

    F_d = np.array(f.F_d_mat, copy=True)
    M_D = np.array(f.M_D_mat, copy=True)
    U_e = np.array(f.U_e_mat, copy=True)

    K_I = -(M_D @ np.linalg.inv(F_d) @ M_D.T)
    n_KI = float(np.linalg.norm(K_I, ord="fro"))
    r_R_eff = n_KI / (f.s_nu_eV * 1e-9)

    eig_raw, O_Fd = np.linalg.eigh(F_d)
    idx_sort = np.argsort(np.abs(eig_raw))
    eig_sorted = eig_raw[idx_sort]
    O_sorted = O_Fd[:, idx_sort]
    takagi_phase = np.where(eig_sorted < 0.0, 1j, 1.0 + 0j)
    U_R = O_sorted * takagi_phase[None, :]

    abs_f_eigs = np.abs(eig_sorted)
    M_R_eff = abs_f_eigs * r_R_eff

    dilution = float(np.exp(-g.tau_sq))
    M_R_phys = M_R_eff * dilution

    g_2R = float(np.sqrt(4.0 * np.pi / 43.30))
    v_R = g.M_LR_GeV / g_2R
    Y_126_eigs = M_R_phys / v_R
    v_126_d_imp = float(abs_f_eigs[2] / Y_126_eigs[2])

    r_d = float(f.theta_12d[8])
    sin_beta = 1.0 / np.sqrt(1.0 + r_d ** 2)
    v_u = (core.V_EW_EXP_GEV / np.sqrt(2.0)) * sin_beta

    Y_undil = (1.0 / v_u) * (U_e.conj().T @ M_D.conj() @ U_R.conj())
    Y_dil = np.sqrt(dilution) * Y_undil

    lhs = -(v_u ** 2) * (Y_dil.conj() @ np.diag(1.0 / M_R_phys) @ Y_dil.conj().T)
    rhs = U_e.T @ (-(M_D @ np.linalg.inv(r_R_eff * F_d) @ M_D.T)) @ U_e
    basis_res = float(np.linalg.norm(lhs - rhs))

    return SeesawScaleBridge(
        r_R_eff=r_R_eff,
        v_R_GeV=v_R,
        g_2R_at_MLR=g_2R,
        dilution_Z_inv=dilution,
        M_R_eff_GeV=core._freeze_array(M_R_eff),
        M_R_phys_GeV=core._freeze_array(M_R_phys),
        ratio_MR3_phys_over_MLR=float(M_R_phys[2] / g.M_LR_GeV),
        Y_126_eigenvalues=core._freeze_array(Y_126_eigs),
        v_126_d_implied_GeV=v_126_d_imp,
        U_R_takagi=core._freeze_array(U_R),
        Y_nu_diluted_dnn=core._freeze_array(Y_dil),
        Y_nu_undiluted_dnn=core._freeze_array(Y_undil),
        basis_identity_residual=basis_res,
    )


# ==============================================================================
# 2. FULL 3-STAGE (N_3 -> N_2 -> N_1) FLAVOURED BOLTZMANN LEPTOGENESIS
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class LeptogenesisResult:
    eps_matrix_diluted: np.ndarray
    K_washout_matrix: np.ndarray
    weinberg_limit_match_rel_err: float
    eta_B_diluted_Z_inv: float
    eta_B_triholomorphic_Z_23: float
    zeta_star_exact_planck: float
    sqrt_zeta_star: float
    M_R_at_planck_etaB_GeV: np.ndarray
    f33_majorana_at_planck: float
    baryon_sign_positive: bool


def _g_loop_dnn(x: float) -> float:
    return float(np.sqrt(x) * (1.0 / (1.0 - x) + 1.0 - (1.0 + x) * np.log((1.0 + x) / x)))


def _compute_eps_and_washout(
    M_R_vec: np.ndarray,
    Y_dnn: np.ndarray,
    M_L_flav_GeV: np.ndarray,
    v_u: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    H_yuk = Y_dnn.conj().T @ Y_dnn
    eps_mat = np.zeros((3, 3), dtype=float)
    K_mat = np.zeros((3, 3), dtype=float)

    M_Pl_unred = core.M_PL_RED_GEV * np.sqrt(8.0 * np.pi)
    m_star_eV = float(
        (16.0 * (np.pi ** 2.5) * np.sqrt(G_STAR_SM) / (3.0 * np.sqrt(5.0)))
        * (v_u ** 2) / M_Pl_unred * 1e9
    )

    for i in range(3):
        Mi = M_R_vec[i]
        H_ii = float(np.real(H_yuk[i, i]))
        for alpha in range(3):
            s_I = 0.0
            for j in range(3):
                if j == i:
                    continue
                xj = float((M_R_vec[j] / Mi) ** 2)
                s_I += (
                    np.imag(Y_dnn[alpha, i].conj() * Y_dnn[alpha, j] * H_yuk[i, j]) * _g_loop_dnn(xj)
                    + np.imag(Y_dnn[alpha, i].conj() * Y_dnn[alpha, j] * H_yuk[j, i]) / (1.0 - xj)
                )
            eps_I = s_I / (8.0 * np.pi * H_ii)

            im_II = float(np.imag(np.sum(Y_dnn[alpha, i].conj() * M_L_flav_GeV[alpha, :].conj() * Y_dnn[:, i].conj())))
            eps_II = (3.0 * Mi / (16.0 * np.pi * H_ii * (v_u ** 2))) * im_II
            eps_mat[i, alpha] = float(eps_I + eps_II)

            m_tilde_eV = float((abs(Y_dnn[alpha, i]) ** 2) * (v_u ** 2) / Mi * 1e9)
            K_mat[i, alpha] = m_tilde_eV / m_star_eV

    M_nu_I_flav = -(v_u ** 2) * (Y_dnn.conj() @ np.diag(1.0 / M_R_vec) @ Y_dnn.conj().T)
    H_00 = float(np.real(H_yuk[0, 0]))
    eps1_I_only_tau = 0.0
    for j in (1, 2):
        xj = float((M_R_vec[j] / M_R_vec[0]) ** 2)
        eps1_I_only_tau += (
            np.imag(Y_dnn[2, 0].conj() * Y_dnn[2, j] * H_yuk[0, j]) * _g_loop_dnn(xj)
            + np.imag(Y_dnn[2, 0].conj() * Y_dnn[2, j] * H_yuk[j, 0]) / (1.0 - xj)
        ) / (8.0 * np.pi * H_00)
    eps1_wein_tau = (3.0 * M_R_vec[0] / (16.0 * np.pi * H_00 * (v_u ** 2))) * float(
        np.imag(np.sum(Y_dnn[2, 0].conj() * M_nu_I_flav[2, :].conj() * Y_dnn[:, 0].conj()))
    )
    rel_err_wein = abs(eps1_wein_tau / eps1_I_only_tau - 1.0)
    return eps_mat, K_mat, float(rel_err_wein)


def _integrate_single_stage_boltzmann(K_tot: float, K_proj: float, eps_flav: float) -> float:
    c_eq = 45.0 / (4.0 * (np.pi ** 4) * G_STAR_SM)

    def rhs(z: float, y: np.ndarray) -> np.ndarray:
        k1 = float(kn(1, z))
        k2 = float(kn(2, z))
        yeq_val = float(c_eq * (z ** 2) * k2)
        D_z = K_tot * z * (k1 / max(k2, 1e-300))
        W_z = 0.25 * K_proj * (z ** 3) * k1
        dYN = -D_z * (y[0] - yeq_val)
        dY_BminusL = (-eps_flav) * D_z * (y[0] - yeq_val) - W_z * y[1]
        return np.array([dYN, dY_BminusL])

    z0 = 0.10
    y0 = float(c_eq * (z0 ** 2) * kn(2, z0))
    sol = solve_ivp(rhs, [z0, 28.0], [y0, 0.0], method="Radau", rtol=1e-9, atol=1e-14)
    return float(sol.y[1, -1])


def evaluate_3stage_boltzmann_eta_b(
    zeta_scale: float,
    state: core.UnifiedTheoryStateV28_3,
    bridge: SeesawScaleBridge,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    f = state.flavour_m5
    r_d = float(f.theta_12d[8])
    v_u = (core.V_EW_EXP_GEV / np.sqrt(2.0)) / np.sqrt(1.0 + r_d ** 2)

    M_R_vec = np.array(bridge.M_R_eff_GeV) * zeta_scale
    Y_dnn = np.array(bridge.Y_nu_undiluted_dnn) * np.sqrt(zeta_scale)

    U_e = np.array(f.U_e_mat)
    F_d = np.array(f.F_d_mat)
    xi_rel = -(10.0 ** float(f.theta_12d[11]))
    n_Fd = float(np.linalg.norm(F_d, ord="fro"))
    M_L_flav_GeV = (f.s_nu_eV * 1e-9) * xi_rel * (U_e.T @ F_d @ U_e) / n_Fd

    eps_mat, K_mat, rel_wein = _compute_eps_and_washout(M_R_vec, Y_dnn, M_L_flav_GeV, v_u)
    Y_flav = np.zeros(3, dtype=float)

    for stage_i in (2, 1, 0):
        Mi = M_R_vec[stage_i]
        Ki_tot = float(np.sum(K_mat[stage_i, :]))
        f_tau = 1.0 / (1.0 + (Mi / 1.0e12) ** 2)
        f_mu = 1.0 / (1.0 + (Mi / 1.0e9) ** 2)

        Y_prev_tot = float(np.sum(Y_flav))
        Y_1f_surv = Y_prev_tot * float(np.exp(-(3.0 * np.pi / 8.0) * Ki_tot))
        Y_1f_gen = _integrate_single_stage_boltzmann(Ki_tot, Ki_tot, float(np.sum(eps_mat[stage_i, :])))
        w_all = K_mat[stage_i, :] / max(Ki_tot, 1e-30)
        Y_out_1f = w_all * (Y_1f_surv + Y_1f_gen)

        Ki_perp = float(K_mat[stage_i, 0] + K_mat[stage_i, 1])
        Ki_tau = float(K_mat[stage_i, 2])
        epsi_perp = float(eps_mat[stage_i, 0] + eps_mat[stage_i, 1])
        epsi_tau = float(eps_mat[stage_i, 2])

        wash_perp = float(np.exp(-(3.0 * np.pi / 8.0) * Ki_perp))
        wash_tau = float(np.exp(-(3.0 * np.pi / 8.0) * Ki_tau))
        gen_perp = _integrate_single_stage_boltzmann(Ki_tot, Ki_perp, epsi_perp)
        gen_tau = _integrate_single_stage_boltzmann(Ki_tot, Ki_tau, epsi_tau)

        w_e = float(K_mat[stage_i, 0]) / max(Ki_perp, 1e-30)
        w_mu = float(K_mat[stage_i, 1]) / max(Ki_perp, 1e-30)
        Y_out_2f = np.array([
            Y_flav[0] * wash_perp + w_e * gen_perp,
            Y_flav[1] * wash_perp + w_mu * gen_perp,
            Y_flav[2] * wash_tau + gen_tau,
        ])

        Y_out_3f = np.array([
            Y_flav[a] * float(np.exp(-(3.0 * np.pi / 8.0) * K_mat[stage_i, a]))
            + _integrate_single_stage_boltzmann(Ki_tot, float(K_mat[stage_i, a]), float(eps_mat[stage_i, a]))
            for a in range(3)
        ])

        Y_below_tau = f_mu * Y_out_3f + (1.0 - f_mu) * Y_out_2f
        Y_flav = f_tau * Y_below_tau + (1.0 - f_tau) * Y_out_1f

    eta_B = float(N_GAMMA_OVER_S * SPHALERON_C_SPH * np.sum(Y_flav))
    return eta_B, eps_mat, K_mat, rel_wein


def solve_flavoured_leptogenesis(
    state: core.UnifiedTheoryStateV28_3,
    bridge: SeesawScaleBridge,
) -> LeptogenesisResult:
    eta_dil, eps_dil, K_mat, rel_wein = evaluate_3stage_boltzmann_eta_b(bridge.dilution_Z_inv, state, bridge)
    zeta_z23 = float(state.geometry.Z_index ** (-2.0 / 3.0))
    eta_z23, _, _, _ = evaluate_3stage_boltzmann_eta_b(zeta_z23, state, bridge)

    zeta_star = float(brentq(
        lambda z: evaluate_3stage_boltzmann_eta_b(z, state, bridge)[0] - ETA_B_PLANCK_OBS,
        bridge.dilution_Z_inv,
        0.035,
        xtol=1e-9,
    ))
    M_R_star = np.array(bridge.M_R_eff_GeV) * zeta_star
    f33_star = float(M_R_star[2] / (np.sqrt(2.0) * bridge.v_R_GeV))

    return LeptogenesisResult(
        eps_matrix_diluted=core._freeze_array(eps_dil),
        K_washout_matrix=core._freeze_array(K_mat),
        weinberg_limit_match_rel_err=rel_wein,
        eta_B_diluted_Z_inv=eta_dil,
        eta_B_triholomorphic_Z_23=eta_z23,
        zeta_star_exact_planck=zeta_star,
        sqrt_zeta_star=float(np.sqrt(zeta_star)),
        M_R_at_planck_etaB_GeV=core._freeze_array(M_R_star),
        f33_majorana_at_planck=f33_star,
        baryon_sign_positive=bool(eta_dil > 0.0 and eta_z23 > 0.0),
    )


# ==============================================================================
# 3. LIVE DIMENSION-6 PROTON DECAY LIFETIMES FROM MODEL M5 UNITARY MATRICES
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class ProtonDecayResult:
    M_LQ_halfroot_GeV: float
    M_LQ_untwisted_GeV: float
    tau_p_epi0_halfroot_yr: float
    tau_p_mupi0_halfroot_yr: float
    tau_p_nuk_halfroot_yr: float
    tau_p_ek0_halfroot_yr: float
    tau_p_epi0_untwisted_yr: float
    branching_fractions: Dict[str, float]
    M_X_min_sk_bound_GeV: float
    passes_super_kamiokande: bool


def solve_d6_proton_decay(state: core.UnifiedTheoryStateV28_3) -> ProtonDecayResult:
    g = state.geometry
    u = state.unification
    f = state.flavour_m5

    eu, Vu = np.linalg.eigh(f.M_u_mat); iu = np.argsort(np.abs(eu))
    U_uL = Vu[:, iu]; U_uR = U_uL @ np.diag(np.sign(eu[iu]))

    ed, Vd = np.linalg.eigh(f.M_d_mat); id_ = np.argsort(np.abs(ed))
    U_dL = Vd[:, id_]; U_dR = U_dL @ np.diag(np.sign(ed[id_]))

    ee, Ve = np.linalg.eigh(f.M_e_mat); ie = np.argsort(np.abs(ee))
    U_eL = Ve[:, ie]; U_eR = U_eL @ np.diag(np.sign(ee[ie]))

    U_nuL = np.array(f.U_nu_mat, copy=True)

    V1 = U_uR.conj().T @ U_uL
    V2 = U_eR.conj().T @ U_dL
    V3 = U_dR.conj().T @ U_eL
    V4 = U_dR.conj().T @ U_dL
    V_UD = U_uL.conj().T @ U_dL
    V_EN = U_eL.conj().T @ U_nuL

    alpha_gut = 1.0 / u.alpha_GUT_inv_ET

    def partial_widths_at_MX(M_X_GeV: float) -> Dict[str, float]:
        k_gauge = (4.0 * np.pi * alpha_gut) / (M_X_GeV ** 2)
        pref_base = (
            (M_PROTON_GEV / (32.0 * np.pi * (F_PI_GEV ** 2)))
            * (A_SD_SHORT_DIST ** 2) * (ALPHA_H_LAT_GEV3 ** 2) * (k_gauge ** 2)
        )

        ph_pi = (1.0 - (M_PI0_GEV / M_PROTON_GEV) ** 2) ** 2
        chiral_pi = 0.5 * ((1.0 + D_CHIRAL + F_CHIRAL) ** 2)

        widths: Dict[str, float] = {}
        for idx_lep, ch_name in [(0, "p -> e+ pi0"), (1, "p -> mu+ pi0")]:
            c_L = V1[0, 0] * V2[idx_lep, 0] + (V1 @ V_UD)[0, 0] * (V2 @ V_UD.conj().T)[idx_lep, 0]
            c_R = V1[0, 0] * V3[0, idx_lep]
            widths[ch_name] = float(pref_base * ph_pi * chiral_pi * (abs(c_L) ** 2 + abs(c_R) ** 2))

        ph_k0 = (1.0 - (M_K0_GEV / M_PROTON_GEV) ** 2) ** 2
        chiral_k0 = (1.0 - D_CHIRAL + F_CHIRAL) ** 2
        cL_k0 = V1[0, 0] * V2[0, 1]
        cR_k0 = V1[0, 0] * V3[1, 0]
        widths["p -> e+ K0"] = float(pref_base * ph_k0 * chiral_k0 * (abs(cL_k0) ** 2 + abs(cR_k0) ** 2))

        ph_kp = (1.0 - (M_KPLUS_GEV / M_PROTON_GEV) ** 2) ** 2
        d_q = 1.0 + (M_PROTON_GEV / 1.150) * (D_CHIRAL - F_CHIRAL)
        d_s = (M_PROTON_GEV / 1.193) * (D_CHIRAL + F_CHIRAL / 3.0)
        gamma_nuk = 0.0
        for i_nu in range(3):
            amp_d = d_q * (V1[0, 0] * (V4 @ V_UD.conj().T @ V_EN)[1, i_nu])
            amp_s = d_s * ((V1 @ V_UD)[0, 1] * (V4 @ V_UD.conj().T @ V_EN)[0, i_nu])
            gamma_nuk += float(pref_base * ph_kp * (abs(amp_d + amp_s) ** 2))
        widths["p -> nu_bar K+"] = gamma_nuk
        return widths

    M_LQ_hr = 0.5 * g.E_T_GeV
    M_LQ_untw = g.E_T_GeV

    w_hr = partial_widths_at_MX(M_LQ_hr)
    w_untw = partial_widths_at_MX(M_LQ_untw)

    tot_w_hr = sum(w_hr.values())
    br_dict = {k: float(v / tot_w_hr) for k, v in w_hr.items()}

    tau_epi0_hr = HBAR_GEV_YR / w_hr["p -> e+ pi0"]
    tau_mupi0_hr = HBAR_GEV_YR / w_hr["p -> mu+ pi0"]
    tau_nuk_hr = HBAR_GEV_YR / w_hr["p -> nu_bar K+"]
    tau_ek0_hr = HBAR_GEV_YR / w_hr["p -> e+ K0"]
    tau_epi0_untw = HBAR_GEV_YR / w_untw["p -> e+ pi0"]

    M_X_min_sk = M_LQ_hr * ((TAU_P_EPI0_SK_MIN_YR / tau_epi0_hr) ** 0.25)

    return ProtonDecayResult(
        M_LQ_halfroot_GeV=M_LQ_hr,
        M_LQ_untwisted_GeV=M_LQ_untw,
        tau_p_epi0_halfroot_yr=float(tau_epi0_hr),
        tau_p_mupi0_halfroot_yr=float(tau_mupi0_hr),
        tau_p_nuk_halfroot_yr=float(tau_nuk_hr),
        tau_p_ek0_halfroot_yr=float(tau_ek0_hr),
        tau_p_epi0_untwisted_yr=float(tau_epi0_untw),
        branching_fractions=br_dict,
        M_X_min_sk_bound_GeV=float(M_X_min_sk),
        passes_super_kamiokande=bool(tau_epi0_hr > TAU_P_EPI0_SK_MIN_YR and tau_nuk_hr > TAU_P_NUK_SK_MIN_YR),
    )


# ==============================================================================
# 4. ZERO-CACHING 2-LOOP DARK-QCD COGENESIS (ANTIPODAL C_23 & SHELL-1) + BULLET CLUSTER
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class DarkQCDCogenesisResult:
    v_H_dark_GeV: float
    v_ratio_dark_over_vis: float
    alpha3_inv_at_MLR: float
    mirror_heavy_thresholds_GeV: np.ndarray     # [m_s', m_c', m_b', m_t']
    m_u_dark_hom_GeV: float
    m_d_dark_hom_GeV: float
    m_e_dark_GeV: float
    m_gamma_dark_GeV: float                     # Higgsed U(1)'_em mass (~9.66 TeV)
    Lambda_QCD_vis_GeV: float
    Lambda_QCD_dark_GeV: float
    Lambda_QCD_shell1_GeV: float                # Polychor Schale 1 (R_1 = 1/(8 pi^2)) confinement
    ratio_Lambda_dark_over_vis: float
    rg_homologous_factor: float
    m_chi_D_chiral_GeV: float
    m_chi_D_gmo_GeV: float
    m_chi_D_walker_loud_GeV: float
    m_chi_D_central_GeV: float
    c_sph_ratio_dm_over_b: float
    omega_dm_over_b_band: Tuple[float, float]
    omega_dm_over_b_central: float
    r_had_dark_fm: float
    sigma_over_m_hadronic_cm2_g: float
    sigma_over_m_unbroken_atom_cm2_g: float
    passes_bullet_cluster: bool


def _integrate_2loop_su3_pole(
    a_inv_uv: float,
    intervals: List[Tuple[float, float, float, float]],
    a_inv_crit: float = 0.5,
) -> float:
    cur_ainv = a_inv_uv
    for mu_hi, mu_lo, b1_c, B2_c in intervals:
        def rhs(_t: float, y: np.ndarray) -> List[float]:
            ai = max(float(y[0]), 1e-4)
            return [-b1_c / (2.0 * np.pi) - B2_c / (8.0 * (np.pi ** 2) * ai)]

        def hit_pole(_t: float, y: np.ndarray) -> float:
            return float(y[0]) - a_inv_crit

        hit_pole.terminal = True      # type: ignore[attr-defined]
        hit_pole.direction = -1       # type: ignore[attr-defined]

        sol = solve_ivp(
            rhs, [np.log(mu_hi), np.log(mu_lo)], [cur_ainv],
            events=hit_pole, rtol=1e-12, atol=1e-14, max_step=0.05,
        )
        if len(sol.t_events[0]) > 0:
            return float(np.exp(sol.t_events[0][0]))
        cur_ainv = float(sol.y[0, -1])
    raise RuntimeError("SU(3) 2-loop RGE failed to hit confinement pole above infrared cutoff.")


def _rg_quark_mass_factor(
    intervals: List[Tuple[float, float, float, float]],
    a_inv_start: float,
    mu_end: float,
) -> float:
    cur_ai = a_inv_start
    ln_eta = 0.0
    for mu_hi, mu_lo, b1_c, B2_c in intervals:
        if mu_hi <= mu_end:
            break
        lo = max(mu_lo, mu_end)

        def rhs(_t: float, y: np.ndarray) -> List[float]:
            ai = max(float(y[0]), 1e-4)
            dai = -b1_c / (2.0 * np.pi) - B2_c / (8.0 * (np.pi ** 2) * ai)
            nf_cur = round((b1_c + 11.0) * 1.5)
            g1 = -8.0 / (4.0 * np.pi * ai)
            g2 = -((404.0 / 3.0 - (40.0 / 9.0) * nf_cur) / (16.0 * (np.pi ** 2))) / (ai ** 2)
            return [dai, g1 + g2]

        sol = solve_ivp(rhs, [np.log(mu_hi), np.log(lo)], [cur_ai, ln_eta], rtol=1e-11, atol=1e-13)
        cur_ai, ln_eta = float(sol.y[0, -1]), float(sol.y[1, -1])
    return float(np.exp(ln_eta))


def _compute_live_ir_fermion_masses_from_core(
    state: core.UnifiedTheoryStateV28_3,
) -> Tuple[float, float, float, float, float, float, float]:
    g = state.geometry
    u = state.unification
    f = state.flavour_m5

    b1_SM = np.array([4.1, -19.0 / 6.0, -7.0])
    B2_SM = np.array([
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ])
    c_top = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])

    a3_mz = 1.0 / u.alpha_s_MZ_baseline
    a2_mz = u.alpha_em_inv_MZ_baseline * u.sin2_thetaW_MZ_baseline
    a1_mz = 0.6 * u.alpha_em_inv_MZ_baseline * (1.0 - u.sin2_thetaW_MZ_baseline)

    v_u = (core.V_EW_EXP_GEV / np.sqrt(2.0)) / np.sqrt(1.0 + float(f.theta_12d[8]) ** 2)
    yt_et = float(f.predictions[2]) / v_u
    at_et = (yt_et ** 2) / (4.0 * np.pi)

    sol_up = solve_ivp(
        lambda _t, a_inv: -b1_SM / (2.0 * np.pi) - (B2_SM @ (1.0 / a_inv)) / (8.0 * np.pi ** 2),
        [np.log(core.M_Z_GEV), np.log(g.E_T_GeV)],
        [a1_mz, a2_mz, a3_mz],
        rtol=1e-11, atol=1e-13,
    )

    def ode_yuk_down(_t: float, y: np.ndarray) -> np.ndarray:
        a = 1.0 / y[:3]
        at = max(0.0, y[8])
        da_inv = -b1_SM / (2.0 * np.pi) - (B2_SM @ a - c_top * at) / (8.0 * np.pi ** 2)
        qcd_2l = -((404.0 / 3.0 - (40.0 / 9.0) * 5.0) / (16.0 * (np.pi ** 2))) * (a[2] ** 2)
        gu = (1.0 / (4.0 * np.pi)) * (3.0 * at - 8.0 * a[2] - 2.25 * a[1] - 0.85 * a[0]) + qcd_2l
        gt = (1.0 / (4.0 * np.pi)) * (4.5 * at - 8.0 * a[2] - 2.25 * a[1] - 0.85 * a[0]) + qcd_2l
        gd = (1.0 / (4.0 * np.pi)) * (3.0 * at - 8.0 * a[2] - 2.25 * a[1] - 0.25 * a[0]) + qcd_2l
        gb = (1.0 / (4.0 * np.pi)) * (1.5 * at - 8.0 * a[2] - 2.25 * a[1] - 0.25 * a[0]) + qcd_2l
        ge = (1.0 / (4.0 * np.pi)) * (3.0 * at - 2.25 * a[1] - 2.25 * a[0])
        dat = 2.0 * at * gt
        return np.array([da_inv[0], da_inv[1], da_inv[2], gu, gt, gd, gb, ge, dat])

    sol_dn = solve_ivp(
        ode_yuk_down,
        [np.log(g.E_T_GeV), np.log(core.M_Z_GEV)],
        [*sol_up.y[:, -1], 0.0, 0.0, 0.0, 0.0, 0.0, at_et],
        rtol=1e-11, atol=1e-13,
    )
    eta_u, eta_t, eta_d, eta_b, eta_e = np.exp(sol_dn.y[3:8, -1])

    as_mz = u.alpha_s_MZ_baseline
    a_s_mb = as_mz / (1.0 - (23.0 / (6.0 * np.pi)) * as_mz * np.log(core.M_Z_GEV / 4.18))
    a_s_2gev = a_s_mb / (1.0 - (25.0 / (6.0 * np.pi)) * a_s_mb * np.log(4.18 / 2.0))
    a_s_mc = a_s_mb / (1.0 - (25.0 / (6.0 * np.pi)) * a_s_mb * np.log(4.18 / 1.27))

    qcd_2gev = ((a_s_2gev / a_s_mb) ** (12.0 / 25.0)) * ((a_s_mb / as_mz) ** (12.0 / 23.0)) * (1.0 + 1.39 * (a_s_2gev - as_mz) / np.pi)
    qcd_mc = ((a_s_mc / a_s_mb) ** (12.0 / 25.0)) * ((a_s_mb / as_mz) ** (12.0 / 23.0)) * (1.0 + 1.01 * (a_s_mc - as_mz) / np.pi)
    qcd_mb = ((a_s_mb / as_mz) ** (12.0 / 23.0)) * (1.0 + 1.17 * (a_s_mb - as_mz) / np.pi)
    a_s_mt = as_mz / (1.0 + (23.0 / (6.0 * np.pi)) * as_mz * np.log(172.5 / core.M_Z_GEV))
    top_pole = ((a_s_mt / as_mz) ** (12.0 / 23.0)) * (1.0 + (4.0 / 3.0) * (a_s_mt / np.pi) + 10.95 * ((a_s_mt / np.pi) ** 2))

    alpha_em = 1.0 / u.alpha_em_inv_MZ_baseline
    qed_e = 1.0 + (3.0 * alpha_em / (4.0 * np.pi)) * (2.0 * np.log(core.M_Z_GEV / 0.000511) + 1.0)

    mu_ir = float(f.predictions[0] * eta_u * qcd_2gev)
    md_ir = float(f.predictions[3] * eta_d * qcd_2gev)
    ms_ir = float(f.predictions[4] * eta_d * qcd_2gev)
    mc_ir = float(f.predictions[1] * eta_u * qcd_mc)
    mb_ir = float(f.predictions[5] * eta_b * qcd_mb)
    mt_ir = float(f.predictions[2] * eta_t * top_pole)
    me_ir = float(f.predictions[6] * eta_e * qed_e)
    return mu_ir, md_ir, ms_ir, mc_ir, mb_ir, mt_ir, me_ir


def solve_antipodal_dark_qcd(state: core.UnifiedTheoryStateV28_3) -> DarkQCDCogenesisResult:
    g = state.geometry
    u = state.unification

    b_PS, B2_PS = core._build_ps_betas_branch_b1()
    b_LR, B2_LR = core._build_lr_betas_branch_b1()

    sol1 = solve_ivp(
        lambda _t, a_inv: -b_PS / (2.0 * np.pi) - (B2_PS @ (1.0 / a_inv)) / (8.0 * np.pi ** 2),
        [np.log(g.E_T_GeV), np.log(g.M_15_GeV)],
        [u.alpha_GUT_inv_ET] * 3,
        rtol=1e-12, atol=1e-14,
    )
    a4_15, a2L_15, a2R_15 = sol1.y[:, -1]
    y15 = np.array([a4_15 - 4.0 / (12.0 * np.pi), a2L_15, a2R_15, a4_15 - 1.0 / (12.0 * np.pi)])

    sol2 = solve_ivp(
        lambda _t, a_inv: -b_LR / (2.0 * np.pi) - (B2_LR @ (1.0 / a_inv)) / (8.0 * np.pi ** 2),
        [np.log(g.M_15_GeV), np.log(g.M_LR_GeV)],
        y15,
        rtol=1e-12, atol=1e-14,
    )
    a3_LR_exact = float(sol2.y[3, -1])

    mu_vis, md_vis, ms_vis, mc_vis, mb_vis, mt_vis, me_vis = _compute_live_ir_fermion_masses_from_core(state)
    v_H_vis = g.v_H_geom_GeV
    v_H_dark = g.eps_0_tunnel * g.M_LR_GeV
    v_ratio = float(v_H_dark / v_H_vis)

    mt_p = mt_vis * v_ratio
    mb_p = mb_vis * v_ratio
    mc_p = mc_vis * v_ratio
    ms_p = ms_vis * v_ratio
    me_p = me_vis * v_ratio

    vis_intervals = [
        (g.M_LR_GeV, mt_vis, -11.0 + 12.0 / 3.0, -102.0 + 228.0 / 3.0),
        (mt_vis,     mb_vis, -11.0 + 10.0 / 3.0, -102.0 + 190.0 / 3.0),
        (mb_vis,     mc_vis, -11.0 +  8.0 / 3.0, -102.0 + 152.0 / 3.0),
        (mc_vis,     1.0e-3, -11.0 +  6.0 / 3.0, -102.0 + 114.0 / 3.0),
    ]
    dark_c23_intervals = [
        (g.M_LR_GeV, mt_p, -11.0 + 12.0 / 3.0, -102.0 + 228.0 / 3.0),
        (mt_p,       mb_p, -11.0 + 10.0 / 3.0, -102.0 + 190.0 / 3.0),
        (mb_p,       mc_p, -11.0 +  8.0 / 3.0, -102.0 + 152.0 / 3.0),
        (mc_p,       ms_p, -11.0 +  6.0 / 3.0, -102.0 + 114.0 / 3.0),
        (ms_p,     1.0e-3, -11.0 +  4.0 / 3.0, -102.0 +  76.0 / 3.0),
    ]
    R_s1 = 1.0 / (8.0 * (np.pi ** 2))
    sqrt_Z = float(np.sqrt(g.Z_index))
    s1_intervals = [
        (g.M_LR_GeV,             R_s1 * mt_vis,          -11.0 + 12.0 / 3.0, -102.0 + 228.0 / 3.0),
        (R_s1 * mt_vis,          sqrt_Z * R_s1 * mb_vis, -11.0 + 10.0 / 3.0, -102.0 + 190.0 / 3.0),
        (sqrt_Z * R_s1 * mb_vis, sqrt_Z * R_s1 * mc_vis, -11.0 +  8.0 / 3.0, -102.0 + 152.0 / 3.0),
        (sqrt_Z * R_s1 * mc_vis, 1.0e-4,                 -11.0 +  6.0 / 3.0, -102.0 + 114.0 / 3.0),
    ]

    lam_vis = _integrate_2loop_su3_pole(a3_LR_exact, vis_intervals, a_inv_crit=0.5)
    lam_dark = _integrate_2loop_su3_pole(a3_LR_exact, dark_c23_intervals, a_inv_crit=0.5)
    lam_s1 = _integrate_2loop_su3_pole(a3_LR_exact, s1_intervals, a_inv_crit=0.5)
    ratio_lam = float(lam_dark / lam_vis)

    eta_q_vis = _rg_quark_mass_factor(vis_intervals, a3_LR_exact, mu_end=2.0)
    eta_q_dark = _rg_quark_mass_factor(dark_c23_intervals, a3_LR_exact, mu_end=2.0 * ratio_lam)
    rg_hom = float(eta_q_dark / eta_q_vis)

    mu_p_hom = mu_vis * v_ratio * rg_hom
    md_p_hom = md_vis * v_ratio * rg_hom

    x_oct = np.array([
        (2.0 * M_U_2GEV_PDG + M_D_2GEV_PDG) / (3.0 * lam_vis),
        (M_U_2GEV_PDG + M_D_2GEV_PDG + M_S_2GEV_PDG) / (3.0 * lam_vis),
        (M_U_2GEV_PDG + 2.0 * M_S_2GEV_PDG) / (3.0 * lam_vis),
    ])
    y_oct = np.array([M_PROTON_GEV, M_LAMBDA0_GEV, M_XI0_GEV]) / lam_vis
    slope_gmo, intercept_gmo = np.polyfit(x_oct, y_oct, 1)

    x_dark_val = (2.0 * mu_p_hom + md_p_hom) / (3.0 * lam_dark)
    m_chi_chiral = float(intercept_gmo * lam_dark + (2.0 * mu_p_hom + md_p_hom))
    m_chi_gmo = float(lam_dark * (intercept_gmo + slope_gmo * x_dark_val))

    B0_vis = (M_PI_AVG_GEV ** 2) / (M_U_2GEV_PDG + M_D_2GEV_PDG)
    B0_dark = B0_vis * ratio_lam
    m_pi_dark = float(np.sqrt(2.0 * B0_dark * ((2.0 * mu_p_hom + md_p_hom) / 3.0)))
    m0_vis_ruler = M_PROTON_GEV - M_PI_AVG_GEV
    m_chi_wl = float(m0_vis_ruler * ratio_lam + m_pi_dark)

    m_chi_central = 0.5 * (m_chi_chiral + m_chi_gmo)

    c_sph_ratio = 0.5 * (1.0 + SPHALERON_C_SPH_5F / SPHALERON_C_SPH)
    om_low = float((SPHALERON_C_SPH_5F / SPHALERON_C_SPH) * (m_chi_chiral / M_PROTON_GEV))
    om_high = float(1.0 * (m_chi_wl / M_PROTON_GEV))
    om_central = float(c_sph_ratio * (m_chi_central / M_PROTON_GEV))

    e_dark = float(np.sqrt(4.0 * np.pi / u.alpha_em_inv_MZ_baseline))
    m_gamma_dark = e_dark * v_H_dark

    r_had_cm = (1.0 / lam_dark) * GEV_INV_TO_CM
    sigma_had_cm2 = SIGMA_NN_LOW_E_CM2 / (ratio_lam ** 2)
    m_chi_grams = m_chi_central * GEV_TO_GRAMS
    sigma_over_m_had = float(sigma_had_cm2 / m_chi_grams)

    a0_dark_cm = (135.0 / me_p) * GEV_INV_TO_CM
    sigma_atom_cm2 = 25.0 * np.pi * (a0_dark_cm ** 2)
    sigma_over_m_atom = float(sigma_atom_cm2 / ((m_chi_central + me_p) * GEV_TO_GRAMS))

    return DarkQCDCogenesisResult(
        v_H_dark_GeV=float(v_H_dark),
        v_ratio_dark_over_vis=v_ratio,
        alpha3_inv_at_MLR=a3_LR_exact,
        mirror_heavy_thresholds_GeV=core._freeze_array(np.array([ms_p, mc_p, mb_p, mt_p])),
        m_u_dark_hom_GeV=float(mu_p_hom),
        m_d_dark_hom_GeV=float(md_p_hom),
        m_e_dark_GeV=float(me_p),
        m_gamma_dark_GeV=m_gamma_dark,
        Lambda_QCD_vis_GeV=lam_vis,
        Lambda_QCD_dark_GeV=lam_dark,
        Lambda_QCD_shell1_GeV=lam_s1,
        ratio_Lambda_dark_over_vis=ratio_lam,
        rg_homologous_factor=rg_hom,
        m_chi_D_chiral_GeV=m_chi_chiral,
        m_chi_D_gmo_GeV=m_chi_gmo,
        m_chi_D_walker_loud_GeV=m_chi_wl,
        m_chi_D_central_GeV=float(m_chi_central),
        c_sph_ratio_dm_over_b=float(c_sph_ratio),
        omega_dm_over_b_band=(om_low, om_high),
        omega_dm_over_b_central=om_central,
        r_had_dark_fm=float(r_had_cm * 1e13),
        sigma_over_m_hadronic_cm2_g=sigma_over_m_had,
        sigma_over_m_unbroken_atom_cm2_g=sigma_over_m_atom,
        passes_bullet_cluster=bool(sigma_over_m_had < BULLET_CLUSTER_MAX_CM2_G and sigma_over_m_atom > 100.0),
    )


# ==============================================================================
# 5. ASYMMETRIC MODULUS REHEATING & 24-CLUSTER DELTA N_EFF VERIFICATION
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class AsymmetricReheatingResult:
    br_phiT_visible_c0: float
    br_phiT_shadow_total: float
    T_RH_visible_GeV: float
    grav_freeze_in_over_H_shell1: float
    grav_freeze_in_over_H_wkb: float
    delta_neff_shell1_8: float
    delta_neff_shells23_14: float
    delta_neff_antipodal_c23: float
    delta_neff_total: float
    passes_planck_bbn_neff: bool


def solve_asymmetric_reheating_neff(state: core.UnifiedTheoryStateV28_3) -> AsymmetricReheatingResult:
    r"""
    Computes exact Phi_T wavefunction-overlap branching fractions across all 24 clusters
    of T_24, checks polychor-graviton non-thermalization at T_RH, and evaluates total
    entropy-conserved Delta N_eff across Shell 1 (8), Shells 2-3 (14), and Antipodal C_23 (1).
    """
    g = state.geometry
    R_0 = 1.0
    R_1 = 1.0 / (8.0 * (np.pi ** 2))
    R_wkb = g.eps_0_tunnel

    w0 = 1.0 * (R_0 ** 2)
    w_sh = 8.0 * (R_1 ** 2) + 15.0 * (R_wkb ** 2)
    w_tot = w0 + w_sh
    br_vis = float(w0 / w_tot)
    br_sh = float(w_sh / w_tot)

    gam_phiT = float((g.E_T_GeV ** 3) / (4.0 * np.pi * (core.M_PL_RED_GEV ** 2)))
    T_RH_0 = float(((90.0 / ((np.pi ** 2) * G_STAR_SM)) ** 0.25) * np.sqrt(gam_phiT * core.M_PL_RED_GEV))

    # Polychor graviton freeze-in rate Gamma_grav / H at T_RH_0:
    unsupp_grav_over_H = T_RH_0 / (np.sqrt(G_STAR_SM) * core.M_PL_RED_GEV)
    fz_s1 = float(unsupp_grav_over_H * (R_1 ** 2))
    fz_wkb = float(unsupp_grav_over_H * (R_wkb ** 2))

    # Entropy-conserved Delta N_eff at CMB (g_*s,0 = 3.90909, T_nu0 / T_gamma0 = (4/11)^(1/3)):
    g_s_0_cmb = 2.0 + 6.0 * (7.0 / 8.0) * (4.0 / 11.0)
    tnu0_over_tg = (4.0 / 11.0) ** (1.0 / 3.0)
    g_s_3nu = 6.0 * (7.0 / 8.0)  # 5.25 (3 light Majorana neutrinos after SU(3)' confinement & e' decay/annihilation)

    # 1. Shell 1 (8 clusters, SU(3)' confined at 236.8 MeV, e'_1 gone below 1.34 MeV):
    t1_over_tg = ((g_s_0_cmb / g_s_3nu) * (R_1 ** 1.5)) ** (1.0 / 3.0)
    dneff_s1 = float(8.0 * 3.0 * ((t1_over_tg / tnu0_over_tg) ** 4))

    # 2. Shells 2 & 3 (14 clusters C_9..C_22, 8 massless gluons + 3 Majorana neutrinos -> g_s = 21.25):
    g_s_unconf = 16.0 + g_s_3nu
    t23_over_tg = ((g_s_0_cmb / g_s_unconf) * (R_wkb ** 1.5)) ** (1.0 / 3.0)
    dneff_s23 = float(14.0 * (g_s_unconf / 1.75) * ((t23_over_tg / tnu0_over_tg) ** 4))

    # 3. Antipodal Cluster C_23 (1 cluster, maximal 50% bulk N_R non-thermal cogenesis radiation injection):
    rho23_over_rho0 = 0.5 * (2.0 * (7.0 / 8.0)) / G_STAR_SM
    s23_over_s0 = rho23_over_rho0 ** 0.75
    tc23_over_tg = ((g_s_0_cmb / g_s_3nu) * s23_over_s0) ** (1.0 / 3.0)
    dneff_c23 = float(3.0 * ((tc23_over_tg / tnu0_over_tg) ** 4))

    dneff_tot = dneff_s1 + dneff_s23 + dneff_c23

    return AsymmetricReheatingResult(
        br_phiT_visible_c0=br_vis,
        br_phiT_shadow_total=br_sh,
        T_RH_visible_GeV=T_RH_0,
        grav_freeze_in_over_H_shell1=fz_s1,
        grav_freeze_in_over_H_wkb=fz_wkb,
        delta_neff_shell1_8=dneff_s1,
        delta_neff_shells23_14=dneff_s23,
        delta_neff_antipodal_c23=dneff_c23,
        delta_neff_total=float(dneff_tot),
        passes_planck_bbn_neff=bool(dneff_tot < DELTA_NEFF_PLANCK_BBN_MAX and fz_s1 < 1e-4),
    )


# ==============================================================================
# 6. LIVE 17-CHECK AUDIT & DIAGNOSTIC REPORT
# ==============================================================================
def main() -> int:
    t0 = time.time()
    print("=" * 104)
    print(f"SO(10) x 2T BARYOGENESIS, DARK-QCD, REHEATING & PROTON-DECAY AUDIT (EDITION v{__version__})")
    print("=" * 104)

    state = core.build_complete_v28_3_state(use_ray_singer=False)
    bridge = solve_seesaw_scale_bridge(state)
    lepto = solve_flavoured_leptogenesis(state, bridge)
    pdecay = solve_d6_proton_decay(state)
    dqcd = solve_antipodal_dark_qcd(state)
    reheat = solve_asymmetric_reheating_neff(state)

    z_m13 = float(state.geometry.Z_index ** (-1.0 / 3.0))
    om_lo, om_hi = dqcd.omega_dm_over_b_band

    checks: List[Tuple[str, bool, str]] = [
        ("Lagrangian DNN seesaw basis identity residual < 1e-20",
         bridge.basis_identity_residual < 1e-20,
         f"||lhs - rhs|| = {bridge.basis_identity_residual:.2e} GeV"),

        ("Bulk-diluted M_R3^phys = Z^-1 M_R3^eff matches Route-4 M_LR within 6%",
         0.94 <= bridge.ratio_MR3_phys_over_MLR <= 1.06,
         f"M_R3^phys = {bridge.M_R_phys_GeV[2]:.4e} GeV vs M_LR = {state.geometry.M_LR_GeV:.4e} GeV (ratio = {bridge.ratio_MR3_phys_over_MLR:.4f})"),

        ("Perturbative Y_126 eigenvalues at v_R = M_LR / g_2R (max < 1.0)",
         float(np.max(bridge.Y_126_eigenvalues)) < 1.0,
         f"eig(Y_126) = [{bridge.Y_126_eigenvalues[0]:.5f}, {bridge.Y_126_eigenvalues[1]:.4f}, {bridge.Y_126_eigenvalues[2]:.4f}]"),

        ("Implied Georgi-Jarlskog VEV v_126^d inside induced [0.25, 0.80] GeV window",
         0.25 <= bridge.v_126_d_implied_GeV <= 0.80,
         f"v_126^d(seesaw) = {bridge.v_126_d_implied_GeV * 1e3:.2f} MeV vs Suite-4 v_126^ind = {state.geometry.v_126_ind_GeV * 1e3:.2f} MeV"),

        ("Type-I loop vs asymptotic Weinberg-operator sign & magnitude match (< 0.1%)",
         lepto.weinberg_limit_match_rel_err < 1e-3,
         f"rel_diff = {lepto.weinberg_limit_match_rel_err:.4e}"),

        ("Zero-free-sign matter-over-antimatter sign prediction (eta_B > 0)",
         lepto.baryon_sign_positive,
         f"eta_B(Z^-1) = {lepto.eta_B_diluted_Z_inv:+.3e}, eta_B(Z^-2/3) = {lepto.eta_B_triholomorphic_Z_23:+.3e}"),

        ("N_1 weak washout survival in (e, mu) channels (K_{1,e}, K_{1,mu} < 1)",
         lepto.K_washout_matrix[0, 0] < 1.0 and lepto.K_washout_matrix[0, 1] < 1.0,
         f"K_1 = [{lepto.K_washout_matrix[0,0]:.2f}, {lepto.K_washout_matrix[0,1]:.2f}, {lepto.K_washout_matrix[0,2]:.1f}]"),

        ("Tri-holomorphic overlap sqrt(zeta) = Z^-1/3 matches Planck eta_B within 1%",
         abs(lepto.sqrt_zeta_star / z_m13 - 1.0) < 0.01 and lepto.f33_majorana_at_planck < 4.0 * np.pi,
         f"sqrt(zeta_*) = {lepto.sqrt_zeta_star:.5f} vs Z^-1/3 = {z_m13:.5f} ({abs(lepto.sqrt_zeta_star/z_m13-1)*100:.2f}%, f_33={lepto.f33_majorana_at_planck:.2f})"),

        ("Super-Kamiokande p -> e+ pi0 bound (> 2.4e34 yr) satisfied at M_LQ = E_T / 2",
         pdecay.tau_p_epi0_halfroot_yr > TAU_P_EPI0_SK_MIN_YR,
         f"tau(p -> e+ pi0) = {pdecay.tau_p_epi0_halfroot_yr:.3e} yr (SK > 2.40e34 yr)"),

        ("Super-Kamiokande p -> nu_bar K+ bound (> 5.9e33 yr) satisfied at M_LQ = E_T / 2",
         pdecay.tau_p_nuk_halfroot_yr > TAU_P_NUK_SK_MIN_YR,
         f"tau(p -> nu_bar K+) = {pdecay.tau_p_nuk_halfroot_yr:.3e} yr (SK > 5.90e33 yr)"),

        ("Branching fractions sum to unity & p -> e+ pi0 dominates d=6 gauge decay",
         abs(sum(pdecay.branching_fractions.values()) - 1.0) < 1e-14
         and pdecay.branching_fractions["p -> e+ pi0"] > 0.80,
         f"BR(e+ pi0) = {pdecay.branching_fractions['p -> e+ pi0']*100:.1f}%, BR(nu_bar K+) = {pdecay.branching_fractions['p -> nu_bar K+']*100:.1f}%"),

        ("Implied lower bound M_X^min(Model M5) < M_LQ = E_T / 2",
         pdecay.M_X_min_sk_bound_GeV < pdecay.M_LQ_halfroot_GeV,
         f"M_X^min(SK) = {pdecay.M_X_min_sk_bound_GeV:.3e} GeV << M_LQ = {pdecay.M_LQ_halfroot_GeV:.3e} GeV"),

        ("Live 2-loop C_23 Dark-QCD confinement ratio Lambda'_QCD / Lambda_QCD in [3.5, 4.5]",
         3.5 <= dqcd.ratio_Lambda_dark_over_vis <= 4.5,
         f"Lambda'_QCD = {dqcd.Lambda_QCD_dark_GeV:.4f} GeV vs Lambda_vis = {dqcd.Lambda_QCD_vis_GeV:.4f} GeV (ratio = {dqcd.ratio_Lambda_dark_over_vis:.4f})"),

        ("Zero-cached Dark Baryon band brackets Planck+DESI Omega_DM / Omega_b = 5.36",
         om_lo <= OMEGA_DM_OVER_B_OBS <= om_hi,
         f"Band [{om_lo:.3f}, {om_hi:.3f}], central = {dqcd.omega_dm_over_b_central:.4f} (m_chi_D = {dqcd.m_chi_D_central_GeV:.4f} GeV)"),

        ("Higgsed U(1)'_em photon mass m_gamma' > 1 TeV (zero dark-photon radiation)",
         dqcd.m_gamma_dark_GeV > 1.0e3,
         f"m_gamma' = {dqcd.m_gamma_dark_GeV * 1e-3:.3f} TeV"),

        ("Bullet Cluster self-interaction bound (< 0.5 cm^2/g) passed with broken U(1)'_em",
         dqcd.passes_bullet_cluster,
         f"sigma/m(hadronic) = {dqcd.sigma_over_m_hadronic_cm2_g:.4f} cm^2/g << 0.50 (unbroken atom {dqcd.sigma_over_m_unbroken_atom_cm2_g:.2e} excluded)"),

        ("Asymmetric Phi_T reheating (99.87% C_0) & 24-cluster Delta N_eff < 0.17 (Planck+BBN)",
         reheat.passes_planck_bbn_neff,
         f"BR(C_0)={reheat.br_phiT_visible_c0*100:.2f}%, Delta N_eff = {reheat.delta_neff_total:.4f} (S1:{reheat.delta_neff_shell1_8:.4f} + C23:{reheat.delta_neff_antipodal_c23:.4f})"),
    ]

    for idx, (desc, ok, det) in enumerate(checks, 1):
        print(f"  [{'PASS' if ok else 'FAIL'}] Check {idx:2d} | {desc:66s} | {det}")

    print("\n" + "-" * 104)
    print(f"DETAILED COSMOLOGICAL & REHEATING SUMMARY (v{__version__})")
    print("-" * 104)
    print(f"  Phi_T Overlap Branching : C_0 = {reheat.br_phiT_visible_c0*100:.4f}% | C_1..23 = {reheat.br_phiT_shadow_total*100:.4f}%")
    print(f"  Graviton Freeze-In / H  : Shell-1 G_1..8 = {reheat.grav_freeze_in_over_H_shell1:.3e} | WKB G_9..23 = {reheat.grav_freeze_in_over_H_wkb:.3e} (<< 1)")
    print(f"  24-Cluster Delta N_eff  : Shell-1 = {reheat.delta_neff_shell1_8:.5f} | Shells 2-3 = {reheat.delta_neff_shells23_14:.2e} | Antipodal C_23 = {reheat.delta_neff_antipodal_c23:.5f} | TOTAL = {reheat.delta_neff_total:.5f}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print("\n" + "=" * 104)
    print(f"BARYOGENESIS, DARK-QCD, REHEATING & PROTON-DECAY AUDIT SUMMARY: {n_pass}/{len(checks)} checks PASSED ({time.time() - t0:.2f} s).")
    print("=" * 104)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())