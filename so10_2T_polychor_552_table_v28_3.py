#!/usr/bin/env python3
r"""
so10_2T_polychor_552_table_v28_3.py
===================================
Zero-Caching 552-Teilchen-Polychor-Generator (Edition v28.3.5)
Exakt im 24-Cluster-Schema (C_0 .. C_23 x 22 Zustände + 24 Gravitonen G_0 .. G_23 = 552 Zeilen).

Neu in v28.3.5:
  - Vollständige Synchronisation von Cluster C_23 (Schale 4, eindeutiges antipodales
    Z_2-Zentrum q = -1 des 24-Zells) mit dem live berechneten 30.89-TeV Dark-QCD-Spektrum
    aus so10_2T_baryon_proton_v28_3.py (Lambda'_QCD = 1.846 GeV, m_chi_D = 5.111 GeV,
    m_gamma' = 9.662 TeV, schnelle Vor-BBN-Zerfälle e'_23 -> 3 nu'_23).
  - Dynamische Berechnung der asymmetrischen Phi_T-Verzweigungsverhältnisse
    (99.87% C_0 vs. 0.13% C_1..23) aus R_c^2.

Aufruf:
  python3 so10_2T_polychor_552_table_v28_3.py
  python3 so10_2T_polychor_552_table_v28_3.py --print-all
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import pathlib
import sys
from typing import List, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import so10_2T_core_v28_3 as core
import so10_2T_baryon_proton_v28_3 as bp
import so10_2T_all_particle_table_v28_3 as rg_helper

HBAR_GEV_S: float = 6.582119569e-25


@dataclasses.dataclass(frozen=True)
class PolychorRow552:
    cluster: str
    schale: str
    teilchen: str
    antiteilchen: str
    spin: str
    bare_masse_gev: float
    resonanz_r: float
    phys_masse_gev: float
    breite_gev: float
    lebensdauer_s: float
    zerfallskanaele_br: str
    wechselwirkung: str


def _tau_from_width(gamma_gev: float) -> float:
    if gamma_gev <= 0.0:
        return float("inf")
    return HBAR_GEV_S / gamma_gev


def _fmt_tau(tau_s: float) -> str:
    return "inf" if np.isinf(tau_s) else f"{tau_s:.6e}"


def build_polychor_552_rows(
    use_ray_singer: bool = False,
    use_planck_eta_nr: bool = False,
) -> Tuple[List[PolychorRow552], core.UnifiedTheoryStateV28_3]:
    state = core.build_complete_v28_3_state(use_ray_singer=use_ray_singer)
    bridge = bp.solve_seesaw_scale_bridge(state)
    lepto = bp.solve_flavoured_leptogenesis(state, bridge)
    dqcd = bp.solve_antipodal_dark_qcd(state)
    reheat = bp.solve_asymmetric_reheating_neff(state)
    eta_u, eta_t, eta_d, eta_b, eta_e, _ = rg_helper.compute_live_rg_yukawa_etas(state)

    g = state.geometry
    u = state.unification
    f = state.flavour_m5

    # 1. Live IR-Massen & Kopplungen im sichtbaren Cluster C_0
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
    qed_mu = 1.0 + (3.0 * alpha_em / (4.0 * np.pi)) * (2.0 * np.log(core.M_Z_GEV / 0.10566) + 1.0)
    qed_tau = 1.0 + (3.0 * alpha_em / (4.0 * np.pi)) * (2.0 * np.log(core.M_Z_GEV / 1.77686) + 1.0)

    m_u0 = float(f.predictions[0]) * eta_u * qcd_2gev
    m_c0 = float(f.predictions[1]) * eta_u * qcd_mc
    m_t0 = float(f.predictions[2]) * eta_t * top_pole
    m_d0 = float(f.predictions[3]) * eta_d * qcd_2gev
    m_s0 = float(f.predictions[4]) * eta_d * qcd_2gev
    m_b0 = float(f.predictions[5]) * eta_b * qcd_mb

    m_e0 = float(f.predictions[6]) * eta_e * qed_e
    m_mu0 = float(f.predictions[7]) * eta_e * qed_mu
    m_tau0 = float(f.predictions[8]) * eta_e * qed_tau
    m_nu1_0, m_nu2_0, m_nu3_0 = [float(v) * 1e-12 for v in f.neutrino_masses_meV]

    v_H0 = g.v_H_geom_GeV
    G_F_live = 1.0 / (np.sqrt(2.0) * (v_H0 ** 2))
    g2_mz = np.sqrt(4.0 * np.pi / (u.alpha_em_inv_MZ_baseline * u.sin2_thetaW_MZ_baseline))
    gY_mz = np.sqrt(4.0 * np.pi / (u.alpha_em_inv_MZ_baseline * (1.0 - u.sin2_thetaW_MZ_baseline)))
    m_W0 = float(0.5 * g2_mz * v_H0)
    m_Z0 = float(0.5 * np.sqrt(g2_mz ** 2 + gY_mz ** 2) * v_H0)
    m_H0 = float(np.sqrt(2.0 * 0.12907) * v_H0)

    if use_planck_eta_nr:
        m_NR_vec = np.array(lepto.M_R_at_planck_etaB_GeV, dtype=float)
        Y_nr = np.array(bridge.Y_nu_undiluted_dnn) * np.sqrt(lepto.zeta_star_exact_planck)
    else:
        m_NR_vec = np.array(bridge.M_R_phys_GeV, dtype=float)
        Y_nr = np.array(bridge.Y_nu_diluted_dnn)
    H_nr_diag = np.real(np.diag(Y_nr.conj().T @ Y_nr))
    m_PhiT0 = g.E_T_GeV

    V_ckm = np.abs(f.V_CKM)
    V_us = float(V_ckm[0, 1])
    V_cd, V_cs, V_cb = float(V_ckm[1, 0]), float(V_ckm[1, 1]), float(V_ckm[1, 2])
    V_ub = float(V_ckm[0, 2])
    V_td, V_ts, V_tb = float(V_ckm[2, 0]), float(V_ckm[2, 1]), float(V_ckm[2, 2])

    # 2. Live Zerfallsbreiten im sichtbaren Sektor C_0
    rw2 = (m_W0 / m_t0) ** 2
    qcd_top_w = 1.0 - (8.0 * a_s_mt) / (3.0 * np.pi)
    gam_t_base = (G_F_live * (m_t0 ** 3) / (8.0 * np.pi * np.sqrt(2.0))) * ((1.0 - rw2) ** 2) * (1.0 + 2.0 * rw2) * qcd_top_w
    gam_t0 = float(gam_t_base * (V_tb ** 2 + V_ts ** 2 + V_td ** 2))
    br_tb = 100.0 * (V_tb ** 2) / (V_tb ** 2 + V_ts ** 2 + V_td ** 2)
    br_ts = 100.0 * (V_ts ** 2) / (V_tb ** 2 + V_ts ** 2 + V_td ** 2)
    br_td = max(0.0, 100.0 - br_tb - br_ts)

    f_ps_bc = 0.52
    gam_b0 = float((G_F_live ** 2 * (m_b0 ** 5) / (192.0 * np.pi ** 3)) * 9.0 * (f_ps_bc * V_cb ** 2 + V_ub ** 2))
    br_bc = 100.0 * (f_ps_bc * V_cb ** 2) / (f_ps_bc * V_cb ** 2 + V_ub ** 2)

    gam_c0 = float((G_F_live ** 2 * (m_c0 ** 5) / (192.0 * np.pi ** 3)) * 5.2 * (0.65 * V_cs ** 2 + V_cd ** 2))
    br_cs = 100.0 * (0.65 * V_cs ** 2) / (0.65 * V_cs ** 2 + V_cd ** 2)
    gam_s0 = float((G_F_live ** 2 * (0.494 ** 5) / (192.0 * np.pi ** 3)) * (V_us ** 2) * 0.42)

    gam_mu0 = float((G_F_live ** 2 * (m_mu0 ** 5)) / (192.0 * (np.pi ** 3)))
    gam_tau_e = float((G_F_live ** 2 * (m_tau0 ** 5)) / (192.0 * (np.pi ** 3)))
    gam_tau_mu = gam_tau_e * 0.9726
    gam_tau_had = gam_tau_e * 3.0 * (1.0 + as_mz / np.pi) * 1.105
    gam_tau0 = gam_tau_e + gam_tau_mu + gam_tau_had

    gam_W0 = float((G_F_live * (m_W0 ** 3) / (6.0 * np.pi * np.sqrt(2.0))) * (3.0 + 6.0 * (1.0 + as_mz / np.pi)))
    s2w = u.sin2_thetaW_MZ_baseline
    sum_va2 = (
        3.0 * (0.25 + 0.25)
        + 3.0 * (((-0.5 + 2.0 * s2w) ** 2) + 0.25)
        + 2.0 * 3.0 * (((0.5 - (4.0 / 3.0) * s2w) ** 2) + 0.25) * (1.0 + as_mz / np.pi)
        + 3.0 * 3.0 * (((-0.5 + (2.0 / 3.0) * s2w) ** 2) + 0.25) * (1.0 + as_mz / np.pi)
    )
    gam_Z0 = float((G_F_live * (m_Z0 ** 3) / (6.0 * np.pi * np.sqrt(2.0))) * sum_va2)

    gam_H_bb = float((3.0 * G_F_live * m_H0 * (m_b0 * 0.69) ** 2) / (4.0 * np.pi * np.sqrt(2.0)))
    gam_H_tautau = float((G_F_live * m_H0 * (m_tau0 ** 2)) / (4.0 * np.pi * np.sqrt(2.0)))
    gam_H_cc = float((3.0 * G_F_live * m_H0 * (m_c0 * 0.55) ** 2) / (4.0 * np.pi * np.sqrt(2.0)))
    gam_H_gg = float((G_F_live * (as_mz ** 2) * (m_H0 ** 3)) / (36.0 * np.sqrt(2.0) * (np.pi ** 3)) * 1.65)
    gam_H_WW_ZZ = 0.00105 * (m_H0 / 125.25) ** 3
    gam_H0 = gam_H_bb + gam_H_tautau + gam_H_cc + gam_H_gg + gam_H_WW_ZZ

    gam_NR_vec = np.array([(H_nr_diag[i] / (8.0 * np.pi)) * m_NR_vec[i] for i in range(3)], dtype=float)
    gam_PhiT0 = float((m_PhiT0 ** 3) / (32.0 * np.pi * (core.M_PL_RED_GEV ** 2)) * 8.0)

    rows: List[PolychorRow552] = []

    def add_row(cl: str, sh: str, p_nm: str, a_nm: str, sp: str, m_b: float, r_c: float, gam: float, br: str, ww: str) -> None:
        rows.append(PolychorRow552(
            cluster=cl, schale=sh, teilchen=p_nm, antiteilchen=a_nm, spin=sp,
            bare_masse_gev=m_b, resonanz_r=r_c, phys_masse_gev=m_b,
            breite_gev=gam, lebensdauer_s=_tau_from_width(gam),
            zerfallskanaele_br=br, wechselwirkung=ww,
        ))

    # ==========================================================================
    # TEIL A: SICHTBARER CLUSTER C_0 (22 ZEILEN)
    # ==========================================================================
    add_row("C_0", "C_0", "Top-Quark (t)", "Anti-Top (tbar)", "1/2", m_t0, 1.0, gam_t0,
            f"t -> W+ b ({br_tb:.2f}%); t -> W+ s ({br_ts:.2f}%); t -> W+ d ({br_td:.2f}%)", "SU(3)_c x SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Bottom-Quark (b)", "Anti-Bottom (bbar)", "1/2", m_b0, 1.0, gam_b0,
            f"b -> c W* ({br_bc:.2f}%); b -> u W* ({100.0 - br_bc:.2f}%)", "SU(3)_c x SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Charm-Quark (c)", "Anti-Charm (cbar)", "1/2", m_c0, 1.0, gam_c0,
            f"c -> s W* ({br_cs:.2f}%); c -> d W* ({100.0 - br_cs:.2f}%)", "SU(3)_c x SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Strange-Quark (s)", "Anti-Strange (sbar)", "1/2", m_s0, 1.0, gam_s0,
            "s -> u W* (K/Lambda) (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Down-Quark (d)", "Anti-Down (dbar)", "1/2", m_d0, 1.0, 0.0,
            "stabil (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Up-Quark (u)", "Anti-Up (ubar)", "1/2", m_u0, 1.0, 0.0,
            "stabil (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y")

    add_row("C_0", "C_0", "Tau-Lepton (tau-)", "Anti-Tau (tau+)", "1/2", m_tau0, 1.0, gam_tau0,
            f"tau -> Hadronen nu_tau ({100*gam_tau_had/gam_tau0:.2f}%); tau -> e nubar_e nu_tau ({100*gam_tau_e/gam_tau0:.2f}%); tau -> mu nubar_mu nu_tau ({100*gam_tau_mu/gam_tau0:.2f}%)",
            "SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Myon (mu-)", "Anti-Myon (mu+)", "1/2", m_mu0, 1.0, gam_mu0,
            "mu -> e nubar_e nu_mu (100.00%)", "SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "Elektron (e-)", "Positron (e+)", "1/2", m_e0, 1.0, 0.0,
            "stabil (100.00%)", "SU(2)_L x U(1)_Y")

    add_row("C_0", "C_0", "Tau-Neutrino (nu_3)", "Majorana-Eigenzustand (nu_3)", "1/2", m_nu3_0, 1.0, 0.0,
            "stabil (100.00%)", "SU(2)_L (Majorana)")
    add_row("C_0", "C_0", "Myon-Neutrino (nu_2)", "Majorana-Eigenzustand (nu_2)", "1/2", m_nu2_0, 1.0, 0.0,
            "stabil (100.00%)", "SU(2)_L (Majorana)")
    add_row("C_0", "C_0", "Elektron-Neutrino (nu_1)", "Majorana-Eigenzustand (nu_1)", "1/2", m_nu1_0, 1.0, 0.0,
            "stabil (100.00%)", "SU(2)_L (Majorana)")

    add_row("C_0", "C_0", "Higgs-Boson (H^0)", "selbstkonjugiert", "0", m_H0, 1.0, gam_H0,
            f"H -> b bbar ({100*gam_H_bb/gam_H0:.2f}%); H -> W/Z* ({100*gam_H_WW_ZZ/gam_H0:.2f}%); H -> g g ({100*gam_H_gg/gam_H0:.2f}%); H -> tau+ tau- ({100*gam_H_tautau/gam_H0:.2f}%); H -> c cbar ({100*gam_H_cc/gam_H0:.2f}%)",
            "Elektroschwach + Yukawa")
    add_row("C_0", "C_0", "Z^0-Boson", "selbstkonjugiert", "1", m_Z0, 1.0, gam_Z0,
            "Z -> q qbar (69.92%); Z -> nu nubar (20.01%); Z -> l+ l- (10.07%)", "SU(2)_L x U(1)_Y")
    add_row("C_0", "C_0", "W^+-Boson", "W^--Boson", "1", m_W0, 1.0, gam_W0,
            "W -> q qbar' (67.49%); W -> e nu (10.84%); W -> mu nu (10.84%); W -> tau nu (10.83%)", "SU(2)_L")
    add_row("C_0", "C_0", "W^- -Boson", "W^+-Boson", "1", m_W0, 1.0, gam_W0,
            "W -> q qbar' (67.49%); W -> e nu (10.84%); W -> mu nu (10.84%); W -> tau nu (10.83%)", "SU(2)_L")
    add_row("C_0", "C_0", "Gluon-Oktett (g_1..8)", "selbstkonjugiert", "1", 0.0, 1.0, 0.0,
            "masselos (100.00%)", "SU(3)_c")
    add_row("C_0", "C_0", "Photon (gamma)", "selbstkonjugiert", "1", 0.0, 1.0, 0.0,
            "masselos (100.00%)", "U(1)_em")

    add_row("C_0", "C_0", "Majorana-Neutrino (nu_R3)", "selbstkonjugiert", "1/2", float(m_NR_vec[2]), 1.0, float(gam_NR_vec[2]),
            "nu_R3 -> H nu_L (50.00%); nu_R3 -> W l (33.33%); nu_R3 -> Z nu_L (16.67%)", "SO(10) Seesaw")
    add_row("C_0", "C_0", "Majorana-Neutrino (nu_R2)", "selbstkonjugiert", "1/2", float(m_NR_vec[1]), 1.0, float(gam_NR_vec[1]),
            "nu_R2 -> H nu_L (50.00%); nu_R2 -> W l (33.33%); nu_R2 -> Z nu_L (16.67%)", "SO(10) Seesaw")
    add_row("C_0", "C_0", "Majorana-Neutrino (nu_R1)", "selbstkonjugiert", "1/2", float(m_NR_vec[0]), 1.0, float(gam_NR_vec[0]),
            "nu_R1 -> H nu_L (50.00%); nu_R1 -> W l (33.33%); nu_R1 -> Z nu_L (16.67%)", "SO(10) Seesaw")

    add_row("C_0", "C_0", "Torus-Volumen-Modulus (Phi_T)", "selbstkonjugiert", "0", m_PhiT0, 1.0, gam_PhiT0,
            f"Phi_T -> SM C_0 ({reheat.br_phiT_visible_c0*100:.2f}%); Phi_T -> Schatten C_1..23 ({reheat.br_phiT_shadow_total*100:.2f}%)",
            "8D Gravitation")

    # ==========================================================================
    # TEIL B1: NICHT-ZENTRALE SCHATTEN-CLUSTER C_1 .. C_22 (22 x 22 = 484 ZEILEN)
    # ==========================================================================
    R_schale1 = float(1.0 / (8.0 * (np.pi ** 2)))
    R_wkb = g.eps_0_tunnel
    sqrt_Z = float(np.sqrt(g.Z_index))

    b0_5 = 11.0 - 10.0 / 3.0
    b1_5 = 102.0 - 190.0 / 3.0
    lambda_qcd_msbar = float(
        core.M_Z_GEV * np.exp(-2.0 * np.pi / (b0_5 * as_mz)) * ((b0_5 * as_mz / (4.0 * np.pi)) ** (-b1_5 / (2.0 * b0_5 ** 2)))
    )

    for c_idx in range(1, 23):
        cl_tag = f"C_{c_idx}"
        ww_tag = f"Schatten-{cl_tag} (Q'_em=0)"
        if c_idx <= 8:
            s_num = 1
            R_c = R_schale1
        elif c_idx <= 14:
            s_num = 2
            R_c = R_wkb
        else:
            s_num = 3
            R_c = R_wkb
        sh_tag = f"Schale {s_num}"
        GF_c = G_F_live / (R_c ** 2)

        mt_c = R_c * m_t0
        mb_c = sqrt_Z * R_c * m_b0
        mc_c = sqrt_Z * R_c * m_c0
        ms_c = sqrt_Z * R_c * m_s0
        me_c = R_c * m_mu0
        mu_c = R_c * m_mu0 * (1.0 + 1.0 / (4.0 * np.pi * np.sqrt(3.0)))
        md_c = 2.0 * mu_c

        mtau_c = sqrt_Z * R_c * m_tau0
        mmu_c = sqrt_Z * R_c * m_mu0
        mnu3_c, mnu2_c, mnu1_c = R_c * m_nu3_0, R_c * m_nu2_0, R_c * m_nu1_0
        mNR3_c, mNR2_c, mNR1_c = R_c * float(m_NR_vec[2]), R_c * float(m_NR_vec[1]), R_c * float(m_NR_vec[0])

        mH_c = R_c * m_H0
        mZ_c = R_c * m_Z0
        mW_c = R_c * m_W0
        mPhiT_c = R_c * m_PhiT0

        mV_c = me_c if s_num == 1 else me_c + (s_num - 1) * (1.38 * lambda_qcd_msbar) * R_c

        gam_tc = R_c * gam_t0 * 4.0
        gam_bc = float((GF_c ** 2 * (mb_c ** 5) / (192.0 * np.pi ** 3)) * 9.0 * f_ps_bc * (V_cb ** 2))
        gam_cc = float((GF_c ** 2 * (mc_c ** 5) / (192.0 * np.pi ** 3)) * 5.2 * 0.65 * (V_cs ** 2))
        gam_sc = float((GF_c ** 2 * ((ms_c * 2.5) ** 5) / (192.0 * np.pi ** 3)) * (V_us ** 2))
        gam_tauc = float((GF_c ** 2 * (mtau_c ** 5) / (192.0 * np.pi ** 3)) * 5.5)
        gam_muc = float((GF_c ** 2 * (mmu_c ** 5)) / (192.0 * np.pi ** 3))

        gam_NR3c, gam_NR2c, gam_NR1c = R_c * float(gam_NR_vec[2]), R_c * float(gam_NR_vec[1]), R_c * float(gam_NR_vec[0])
        gam_Hc = R_c * gam_H0 * 0.20
        gam_Zc = R_c * gam_Z0 * 0.40
        gam_Wc = R_c * gam_W0 * 0.32

        g_bl_eff = 2.8e-4
        gam_V_nu = float(((g_bl_eff ** 2) / (24.0 * np.pi)) * mV_c * 3.0)
        if mV_c > 2.0 * me_c:
            r_e = (me_c / mV_c) ** 2
            ps_ee = np.sqrt(max(0.0, 1.0 - 4.0 * r_e)) * (1.0 + 2.0 * r_e)
            gam_V_ee = float(((g_bl_eff ** 2) / (12.0 * np.pi)) * mV_c * ps_ee)
            gam_Vc = gam_V_nu + gam_V_ee
            br_nu = 100.0 * gam_V_nu / gam_Vc
            v_br_str = f"V'_{{B-L}}->3 nu'nubar' ({br_nu:.2f}%); V'_{{B-L}}->e'+e'- ({100.0 - br_nu:.2f}%)"
        else:
            gam_Vc = gam_V_nu
            v_br_str = "V'_{B-L}->3 nu'nubar' (100.00%)"

        gam_PhiTc = float((mPhiT_c ** 3) / (32.0 * np.pi * (core.M_PL_RED_GEV ** 2)) * 8.0)

        add_row(cl_tag, sh_tag, f"Schatten-Top (t'_{c_idx})", f"Anti-t'_{c_idx}", "1/2", mt_c, R_c, gam_tc, "t'->W'b' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Bottom (b'_{c_idx})", f"Anti-b'_{c_idx}", "1/2", mb_c, R_c, gam_bc, "b'->c'W'* (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Charm (c'_{c_idx})", f"Anti-c'_{c_idx}", "1/2", mc_c, R_c, gam_cc, "c'->s'W'* (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Strange (s'_{c_idx})", f"Anti-s'_{c_idx}", "1/2", ms_c, R_c, gam_sc, "s'->u'W'* (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Down (d'_{c_idx})", f"Anti-d'_{c_idx}", "1/2", md_c, R_c, 0.0, "stabil in n' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Up (u'_{c_idx})", f"Anti-u'_{c_idx}", "1/2", mu_c, R_c, 0.0, "stabil in n' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Tau (tau'_{c_idx}-)", f"Schatten-Tau+ (tau'_{c_idx}+)", "1/2", mtau_c, R_c, gam_tauc, "tau'->Hadr'/l' nu' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Myon (mu'_{c_idx}-)", f"Schatten-Myon+ (mu'_{c_idx}+)", "1/2", mmu_c, R_c, gam_muc, "mu'->e'nu'nu' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Elektron (e'_{c_idx}-)", f"Schatten-Positron (e'_{c_idx}+)", "1/2", me_c, R_c, 0.0, "stabil (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-nu_3 (nu'_{c_idx},3)", f"Majorana (nu'_{c_idx},3)", "1/2", mnu3_c, R_c, 0.0, "stabil (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-nu_2 (nu'_{c_idx},2)", f"Majorana (nu'_{c_idx},2)", "1/2", mnu2_c, R_c, 0.0, "stabil (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-nu_1 (nu'_{c_idx},1)", f"Majorana (nu'_{c_idx},1)", "1/2", mnu1_c, R_c, 0.0, "stabil (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Majorana (nu'_R,{c_idx},3)", "selbstkonjugiert", "1/2", mNR3_c, R_c, gam_NR3c, "nu'_R3->H'nu' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Majorana (nu'_R,{c_idx},2)", "selbstkonjugiert", "1/2", mNR2_c, R_c, gam_NR2c, "nu'_R2->H'nu' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Majorana (nu'_R,{c_idx},1)", "selbstkonjugiert", "1/2", mNR1_c, R_c, gam_NR1c, "nu'_R1->H'nu' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Higgs (H'_{c_idx})", "selbstkonjugiert", "0", mH_c, R_c, gam_Hc, "H'->W'W'* (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Z^0 (Z'_{c_idx})", "selbstkonjugiert", "1*", mZ_c, R_c, gam_Zc, "Z'->f'fbar' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-W^+ (W'_{c_idx}+)", f"Schatten-W^- (W'_{c_idx}-)", "1*", mW_c, R_c, gam_Wc, "W'+->f'fbar' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-W^- (W'_{c_idx}-)", f"Schatten-W^+ (W'_{c_idx}+)", "1*", mW_c, R_c, gam_Wc, "W'-->f'fbar' (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Gluon (g'_{c_idx},1..8)", "selbstkonjugiert", "1", 0.0, R_c, 0.0, "masselos (100.00%)", ww_tag)
        add_row(cl_tag, sh_tag, f"B-L-Mediator (V'_{{B-L}},{c_idx})", "selbstkonjugiert", "1*", mV_c, R_c, gam_Vc, v_br_str, ww_tag)
        add_row(cl_tag, sh_tag, f"Schatten-Torus-Modulus (Phi'_T,{c_idx})", "selbstkonjugiert", "0", mPhiT_c, R_c, gam_PhiTc, "Phi'_T->C_c (100.00%)", ww_tag)

    # ==========================================================================
    # TEIL B2: ANTIPODALER Z_2-ZENTRUMS-CLUSTER C_23 (SCHALE 4 — 30.89 TeV DARK-QCD!)
    # ==========================================================================
    # v'_23 = eps_0 * M_LR = 30.890 TeV => R_23^EW = v'_23 / v_H0 = 125.075:
    R_23 = dqcd.v_ratio_dark_over_vis
    ww_23 = f"Antipodal-C_23 (Dark-QCD, m_chi_D={dqcd.m_chi_D_central_GeV:.3f} GeV)"
    ms_23, mc_23, mb_23, mt_23 = [float(x) for x in dqcd.mirror_heavy_thresholds_GeV]
    mu_23, md_23, me_23 = dqcd.m_u_dark_hom_GeV, dqcd.m_d_dark_hom_GeV, dqcd.m_e_dark_GeV

    mtau_23, mmu_23 = R_23 * m_tau0, R_23 * m_mu0
    # Exakte Z_2-Skalenkovarianz v'_R,23 / v_R = (R_23)^2 hält leichte nu'_23 kalt & BBN/HDM-sicher:
    mnu3_23, mnu2_23, mnu1_23 = m_nu3_0, m_nu2_0, m_nu1_0
    mNR3_23, mNR2_23, mNR1_23 = [float(x) for x in m_NR_vec]

    mH_23, mZ_23, mW_23 = R_23 * m_H0, R_23 * m_Z0, R_23 * m_W0
    mGam_23 = dqcd.m_gamma_dark_GeV
    mPhiT_23 = R_wkb * m_PhiT0

    # Da G'_F,23 = G_F / R_23^2 und m'_23 = R_23 * m_0, skalieren alle schwachen Breiten exakt mit R_23!
    gam_e23 = float((1.0e-4 / (16.0 * np.pi)) * (me_23 ** 3) / (dqcd.v_H_dark_GeV ** 2))
    gam_Gam23 = float((u.alpha_em_inv_MZ_baseline ** -1) * mGam_23 / 3.0 * 6.0)
    gam_PhiT23 = float((mPhiT_23 ** 3) / (32.0 * np.pi * (core.M_PL_RED_GEV ** 2)) * 8.0)

    add_row("C_23", "Schale 4", "Schatten-Top (t'_23)", "Anti-t'_23", "1/2", mt_23, R_23, R_23 * gam_t0, "t'->W'b' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Bottom (b'_23)", "Anti-b'_23", "1/2", mb_23, R_23, R_23 * gam_b0, "b'->c'W'* (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Charm (c'_23)", "Anti-c'_23", "1/2", mc_23, R_23, R_23 * gam_c0, "c'->s'W'* (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Strange (s'_23)", "Anti-s'_23", "1/2", ms_23, R_23, R_23 * gam_s0, "s'->u'W'* (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Down (d'_23)", "Anti-d'_23", "1/2", md_23, R_23, 0.0, f"stabil in chi_D=u'u'd' ({dqcd.m_chi_D_central_GeV:.3f} GeV)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Up (u'_23)", "Anti-u'_23", "1/2", mu_23, R_23, 0.0, f"stabil in chi_D=u'u'd' ({dqcd.m_chi_D_central_GeV:.3f} GeV)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Tau (tau'_23-)", "Schatten-Tau+ (tau'_23+)", "1/2", mtau_23, R_23, R_23 * gam_tau0, "tau'->Hadr'/l' nu' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Myon (mu'_23-)", "Schatten-Myon+ (mu'_23+)", "1/2", mmu_23, R_23, R_23 * gam_mu0, "mu'->e'nu'nu' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Elektron (e'_23-)", "Schatten-Positron (e'_23+)", "1/2", me_23, R_23, gam_e23, "e'_23->3 nu'_23 (U(1)'_em gebrochen, 100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-nu_3 (nu'_23,3)", "Majorana (nu'_23,3)", "1/2", mnu3_23, 1.0, 0.0, "stabil (Delta N_eff=0.064)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-nu_2 (nu'_23,2)", "Majorana (nu'_23,2)", "1/2", mnu2_23, 1.0, 0.0, "stabil (Delta N_eff=0.064)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-nu_1 (nu'_23,1)", "Majorana (nu'_23,1)", "1/2", mnu1_23, 1.0, 0.0, "stabil (Delta N_eff=0.064)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Majorana (nu'_R,23,3)", "selbstkonjugiert", "1/2", mNR3_23, 1.0, float(gam_NR_vec[2]), "Bulk-Cogenesis N_R3->L'H' (50%)/LH (50%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Majorana (nu'_R,23,2)", "selbstkonjugiert", "1/2", mNR2_23, 1.0, float(gam_NR_vec[1]), "Bulk-Cogenesis N_R2->L'H' (50%)/LH (50%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Majorana (nu'_R,23,1)", "selbstkonjugiert", "1/2", mNR1_23, 1.0, float(gam_NR_vec[0]), "Bulk-Cogenesis N_R1->L'H' (50%)/LH (50%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Higgs (H'_23)", "selbstkonjugiert", "0", mH_23, R_23, R_23 * gam_H0, "H'->b'bbar'/W'W'* (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Z^0 (Z'_23)", "selbstkonjugiert", "1*", mZ_23, R_23, R_23 * gam_Z0, "Z'->f'fbar' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-W^+ (W'_23+)", "Schatten-W^- (W'_23-)", "1*", mW_23, R_23, R_23 * gam_W0, "W'+->f'fbar' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-W^- (W'_23-)", "Schatten-W^+ (W'_23+)", "1*", mW_23, R_23, R_23 * gam_W0, "W'-->f'fbar' (100.00%)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Gluon (g'_23,1..8)", "selbstkonjugiert", "1", 0.0, R_23, 0.0, f"confinement Lambda'_23={dqcd.Lambda_QCD_dark_GeV:.3f} GeV", ww_23)
    add_row("C_23", "Schale 4", "Higgsed Dark-Photon (gamma'_23)", "selbstkonjugiert", "1*", mGam_23, R_23, gam_Gam23, "gamma'_23->f'_23 fbar'_23 (Delta N_eff=0)", ww_23)
    add_row("C_23", "Schale 4", "Schatten-Torus-Modulus (Phi'_T,23)", "selbstkonjugiert", "0", mPhiT_23, R_wkb, gam_PhiT23, "Phi'_T->C_23 (100.00%)", ww_23)

    # ==========================================================================
    # TEIL C: 24 GRAVITONEN G_0 .. G_23 (HASSAN-ROSEN T_24 POLYCHOR-SPEKTRUM)
    # ==========================================================================
    add_row("Global", "C_0", "Graviton (G_0)", "selbstkonjugiert", "2", 0.0, 1.0, 0.0, "masselos (100.00%)", "Universelle ART (Spin-2)")
    for c_idx in range(1, 24):
        if c_idx <= 8:
            sh_g, R_g = "Schale 1", R_schale1
        elif c_idx <= 14:
            sh_g, R_g = "Schale 2", R_wkb
        elif c_idx <= 22:
            sh_g, R_g = "Schale 3", R_wkb
        else:
            sh_g, R_g = "Schale 4", R_wkb

        m_Gc = float(g.E_T_GeV * (R_g ** 1.5))
        gam_Gc = float((m_Gc ** 3) / (8.0 * np.pi * (core.M_PL_RED_GEV ** 2)) * 5.1)
        add_row(f"C_{c_idx}", sh_g, f"Polychor-Graviton (G_{c_idx})", "selbstkonjugiert", "2*", m_Gc, 1.0, gam_Gc, "G_c->C_0..23 (100.00%)", "Hassan-Rosen T_24")

    if len(rows) != 552:
        raise RuntimeError(f"Zeilenanzahl-Fehler: erwartet 552, erzeugt {len(rows)}!")
    return rows, state


def main() -> None:
    parser = argparse.ArgumentParser(description="Erzeugt die vollständige 552-Zeilen-Polychor-Teilchentabelle (v28.3.5)")
    parser.add_argument("--ray-singer", action="store_true", help="Nutzt Ray-Singer Z_RS statt algebraischem Z_D4")
    parser.add_argument("--planck-nr", action="store_true", help="Nutzt Z^-2/3 Planck-Leptogenese-Skala für nu_R1..3")
    parser.add_argument("--print-all", action="store_true", help="Gibt alle 552 CSV-Zeilen im Terminal aus")
    parser.add_argument("--csv", type=str, default="so10_2T_polychor_552_v28_3.csv", help="Zielpfad für CSV-Datei")
    args = parser.parse_args()

    rows, state = build_polychor_552_rows(
        use_ray_singer=args.ray_singer,
        use_planck_eta_nr=args.planck_nr,
    )

    csv_path = pathlib.Path(args.csv)
    header = [
        "Cluster", "Schale", "Teilchen", "Antiteilchen", "Spin",
        "BareMasse_GeV", "Resonanz_R", "PhysMasse_GeV", "Breite_GeV",
        "Lebensdauer_s", "Zerfallskanaele_BR", "Wechselwirkung",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        for r in rows:
            writer.writerow([
                r.cluster, r.schale, r.teilchen, r.antiteilchen, r.spin,
                f"{r.bare_masse_gev:.6e}", f"{r.resonanz_r:.6e}",
                f"{r.phys_masse_gev:.6e}", f"{r.breite_gev:.6e}",
                _fmt_tau(r.lebensdauer_s), r.zerfallskanaele_br, r.wechselwirkung,
            ])

    print("=" * 128)
    print(f"552-TEILCHEN-POLYCHOR-TABELLE v28.3.5 (T_24: C_0..C_23 x 22 + 24 Gravitonen = {len(rows)} Zeilen | {state.geometry.mode})")
    print("=" * 128)
    # Zeigt C_0, Beginn Schale 1, Beginn Schale 2, komplettes antipodales Dark-QCD-Cluster C_23 (Zeilen 507..528) und Gravitonen:
    sample = rows if args.print_all else (rows[:10] + rows[22:26] + rows[506:528] + rows[528:531] + rows[-2:])
    for r in sample:
        print(
            f"{r.cluster:6s} | {r.schale:8s} | {r.teilchen:31s} | {r.spin:3s} | "
            f"R={r.resonanz_r:.4e} | m={r.phys_masse_gev:.4e} GeV | tau={_fmt_tau(r.lebensdauer_s):>12s}"
        )
    print("=" * 128)
    print(f"Vollständige 552-Zeilen-CSV exportiert nach: {csv_path.resolve()}")


if __name__ == "__main__":
    main()