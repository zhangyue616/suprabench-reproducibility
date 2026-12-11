#!/usr/bin/env python3
"""3D Complementarity Analysis: Strictly Fold-Locked 3D Host-Guest Complementarity Benchmark.

Evaluates partner-separable 3D conformer descriptors against 2D packing-electrostatic proxies.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import json
import math
import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning)

PROTO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROTO_ROOT / "results"
PAPER_ROOT = PROTO_ROOT.parents[1]
SCRUB_ROOT = Path(__file__).resolve().parents[2]
REV_COMPUTE = Path(__file__).resolve().parents[2] / "results" / "core_benchmark"
REV_RESULTS = REV_COMPUTE / "results"
EXT_CSV = REV_COMPUTE / "external_itc" / "external_itc_harmonized.csv"

CONFORMER_SEED = 20261207
LEDGER_SCHEMA_VERSION = "mol3d_conformer_v2"
SEEDS = [0, 1, 2, 3, 4]
INNER_K = 4

NULL_MODELS_TUNED = [
    "sim_knn_tuned",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
ALL_FAMILIES = [
    "cyclodextrin",
    "cucurbituril",
    "calixarene",
    "other",
    "cavitand",
    "pillararene",
    "cyclophane",
    "crown_ether",
]
SUPPORTED_FAMILIES = ["cyclodextrin", "cucurbituril", "calixarene", "other"]
FAMILY_DISPLAY = {
    "cyclodextrin": "cyclodextrin",
    "cucurbituril": "cucurbituril",
    "calixarene": "calixarene",
    "other": "miscellaneous_hosts",
    "cavitand": "cavitand",
    "pillararene": "pillararene",
    "cyclophane": "cyclophane",
    "crown_ether": "crown_ether",
}

LEGACY_D3_COLS = [
    "guest_Asphericity",
    "guest_Eccentricity",
    "guest_InertialShapeFactor",
    "guest_NPR1",
    "guest_NPR2",
    "guest_RadiusOfGyration",
    "guest_SpherocityIndex",
    "guest_PMI1",
    "guest_PMI2",
    "guest_PMI3",
]

MOL3D_COLS = [
    "vol_3d",
    "labute_asa",
    "rg_3d",
    "L1_3d",
    "L2_3d",
    "L3_3d",
    "asphericity_3d",
    "spherocity_3d",
    "npr1_3d",
    "npr2_3d",
    "pore_diam_3d",
    "q_min",
    "q_max",
    "q_pos_sum",
    "q_neg_sum",
    "dipole_3d",
    "peoe_polar_frac",
    "peoe_hydrophobic_frac",
    "max_macrocycle_ring_size",
    "frac_rot_nonring_bonds",
    "topo_flex_phi",
]

PAIR3D_INTER_COLS = [
    "vol_ratio_g_over_h",
    "rebek_dev_vh",
    "vol_ratio_g_over_vcav",
    "rebek_dev_vcav",
    "cross_fit_L2",
    "cross_fit_L3",
    "cross_fit_L1",
    "cross_area_ratio",
    "pore_clearance_L2",
    "pore_clearance_L3",
    "rg_ratio_g_over_h",
    "shape_asph_diff",
    "shape_sphero_prod",
    "elec_portal_hmin_gmax",
    "elec_portal_hmax_gmin",
    "elec_sum_complement",
    "dipole_prod_norm",
    "hydrophobic_frac_prod",
    "hydrophobic_buriable_asa",
    "guest_hydrophobic_burial_frac",
    "polar_frac_abs_diff",
    "polar_apolar_cross_mismatch",
    "preorg_minus_guest_rot",
]

COMP3D_MODELS = [
    "3D_FullComp_RF",
    "3D_FullComp_LGBM",
    "3D_FullComp_XGB",
    "3D_ScaleFreeComp_RF",
    "3D_InterComp_RF",
]
PROXY_MODEL = "2D_PackingElecProxy_RF"
ALL_COMP3D_MODELS = COMP3D_MODELS + [PROXY_MODEL]
PROXY_MOLS = [
    "labute_asa", "mol_mr", "max_macrocycle_ring_size", "frac_rot_nonring_bonds",
    "topo_flex_phi", "q_min", "q_max", "q_pos_sum", "q_neg_sum",
    "peoe_polar_frac", "peoe_hydrophobic_frac",
]
PROXY_INTER = [
    "guest_host_labute_asa_ratio", "guest_host_molmr_ratio",
    "negative_host_positive_guest_charge_product", "positive_host_negative_guest_charge_product",
    "opposite_charge_sum_products", "nonpolar_area_fraction_product",
    "polar_area_fraction_abs_diff", "polar_nonpolar_cross_product",
    "host_macrocycle_guest_rotatable_bond_difference",
]

SPECTATOR_CANON_SMILES = {
    "[Li+]",
    "[Na+]",
    "[K+]",
    "[Rb+]",
    "[Cs+]",
    "[NH4+]",
    "[F-]",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "F",
    "Cl",
    "Br",
    "I",
    "O",
    "[H+]",
    "[OH-]",
    "F[P-](F)(F)(F)(F)F",
    "FB(F)(F)[F-]",
    "[O-]Cl(=O)(=O)=O",
    "O=[N+]([O-])[O-]",
    "O=S(=O)([O-])[O-]",
    "O=C([O-])C(F)(F)F",
    "O=S(=O)([O-])C(F)(F)F",
}


def std_r2(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or np.var(y) <= 1e-12:
        return np.nan
    return float(r2_score(y, p))


def grd_r2(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or np.var(y) <= 1e-12 or np.std(p) <= 1e-9:
        return np.nan
    return float(r2_score(y, p))


def safe_spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or len(np.unique(p)) < 2:
        return np.nan
    val = float(spearmanr(y, p).statistic)
    return val if math.isfinite(val) else np.nan


def select_active_fragments(raw_mol: Chem.Mol) -> list[Chem.Mol]:
    frags = list(Chem.GetMolFrags(raw_mol, asMols=True, sanitizeFrags=True))
    if len(frags) == 1:
        return frags
    non_spec = [
        f for f in frags if Chem.MolToSmiles(f, canonical=True) not in SPECTATOR_CANON_SMILES
    ]
    if not non_spec:
        non_water = [f for f in frags if Chem.MolToSmiles(f, canonical=True) != "O"]
        pool = non_water if non_water else frags
        cations = [f for f in pool if Chem.GetFormalCharge(f) > 0]
        target_pool = cations if cations else pool
        best = max(
            target_pool,
            key=lambda f: (
                abs(Chem.GetFormalCharge(f)),
                f.GetNumHeavyAtoms(),
                max(a.GetAtomicNum() for a in f.GetAtoms()),
            ),
        )
        return [best]
    if len(non_spec) == 1:
        return non_spec
    non_spec_sorted = sorted(non_spec, key=lambda f: f.GetNumHeavyAtoms(), reverse=True)
    if non_spec_sorted[0].GetNumHeavyAtoms() >= 2 * non_spec_sorted[1].GetNumHeavyAtoms():
        return [non_spec_sorted[0]]
    return non_spec_sorted


def macrocycle_candidates(mol: Chem.Mol) -> list[list[int]]:
    graph = nx.Graph([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()])
    return [
        cycle
        for component in nx.biconnected_components(graph) if len(component) >= 12
        for cycle in nx.minimum_cycle_basis(graph.subgraph(component))
        if len(cycle) >= 12
    ]


def embed_and_relax_single(frag: Chem.Mol) -> tuple[Chem.Mol, int, str, str]:
    n_heavy = frag.GetNumHeavyAtoms()
    if n_heavy > 160:
        m_work = Chem.Mol(frag)
        ps_big = AllChem.ETKDGv3()
        ps_big.randomSeed = CONFORMER_SEED
        ps_big.useRandomCoords = True
        ps_big.maxIterations = 15
        ps_big.numThreads = 1
        cid = AllChem.EmbedMolecule(m_work, ps_big)
        if cid < 0:
            ps_big.enforceChirality = False
            cid = AllChem.EmbedMolecule(m_work, ps_big)
        if cid < 0:
            return Chem.AddHs(frag), -1, "failed", "none"
        mh = Chem.AddHs(m_work, addCoords=True)
        status = "etkdgv3_random_coords"
    elif n_heavy > 70:
        mh = Chem.AddHs(frag)
        ps_macro = AllChem.ETKDGv3()
        ps_macro.randomSeed = CONFORMER_SEED
        ps_macro.useRandomCoords = True
        ps_macro.maxIterations = 25
        ps_macro.numThreads = 1
        cid = AllChem.EmbedMolecule(mh, ps_macro)
        if cid < 0:
            ps_macro.enforceChirality = False
            ps_macro.maxIterations = 15
            cid = AllChem.EmbedMolecule(mh, ps_macro)
        status = "etkdgv3_random_coords" if cid >= 0 else "failed"
    else:
        mh = Chem.AddHs(frag)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = CONFORMER_SEED
        ps.maxIterations = 50
        ps.numThreads = 1
        cid = AllChem.EmbedMolecule(mh, ps)
        status = "etkdgv3"
        if cid < 0:
            ps_rand = AllChem.ETKDGv3()
            ps_rand.randomSeed = CONFORMER_SEED
            ps_rand.useRandomCoords = True
            ps_rand.maxIterations = 40
            ps_rand.numThreads = 1
            cid = AllChem.EmbedMolecule(mh, ps_rand)
            if cid < 0:
                ps_rand.enforceChirality = False
                ps_rand.maxIterations = 20
                cid = AllChem.EmbedMolecule(mh, ps_rand)
            status = "etkdgv3_random_coords" if cid >= 0 else "failed"
    ff_used = "none"
    max_ff_iters = 100 if n_heavy > 160 else 250
    if cid >= 0 and mh.GetNumAtoms() > 1:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mh):
                AllChem.MMFFOptimizeMolecule(
                    mh, mmffVariant="MMFF94s", maxIters=max_ff_iters, confId=cid
                )
                ff_used = "MMFF94s"
            elif AllChem.UFFHasAllMoleculeParams(mh):
                AllChem.UFFOptimizeMolecule(mh, maxIters=max_ff_iters, confId=cid)
                ff_used = "UFF"
            else:
                ff_used = "unrelaxed"
        except Exception:
            ff_used = "unrelaxed"
    elif cid >= 0:
        ff_used = "monoatomic"
    return mh, cid, status, ff_used


def compute_legacy_guest_d3(raw_smiles: str) -> tuple[bool, list[float]]:
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None or mol.GetNumHeavyAtoms() > 70:
        return False, [np.nan] * 10
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 0
    ps.useRandomCoords = True
    ps.maxIterations = 200
    ps.numThreads = 1
    cid = AllChem.EmbedMolecule(mh, ps)
    if cid < 0:
        return False, [np.nan] * 10
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=200, confId=cid)
    except Exception:
        pass
    try:
        vals = [
            float(Descriptors3D.Asphericity(mh, confId=cid)),
            float(Descriptors3D.Eccentricity(mh, confId=cid)),
            float(Descriptors3D.InertialShapeFactor(mh, confId=cid)),
            float(Descriptors3D.NPR1(mh, confId=cid)),
            float(Descriptors3D.NPR2(mh, confId=cid)),
            float(Descriptors3D.RadiusOfGyration(mh, confId=cid)),
            float(Descriptors3D.SpherocityIndex(mh, confId=cid)),
            float(Descriptors3D.PMI1(mh, confId=cid)),
            float(Descriptors3D.PMI2(mh, confId=cid)),
            float(Descriptors3D.PMI3(mh, confId=cid)),
        ]
        if not all(np.isfinite(v) for v in vals):
            return False, [np.nan] * 10
        return True, vals
    except Exception:
        return False, [np.nan] * 10


def compute_mol3d_worker(raw_smiles: str) -> dict[str, Any]:
    pt = Chem.GetPeriodicTable()
    raw_mol = Chem.MolFromSmiles(raw_smiles)
    if raw_mol is None:
        raise ValueError(f"Invalid SMILES: {raw_smiles}")

    active_frags = select_active_fragments(raw_mol)
    active_smiles = ".".join(Chem.MolToSmiles(f, canonical=True) for f in active_frags)
    combined_active = active_frags[0]
    for extra in active_frags[1:]:
        combined_active = Chem.CombineMols(combined_active, extra)
    Chem.SanitizeMol(combined_active)

    n_heavy = combined_active.GetNumHeavyAtoms()
    n_heavy_bonds = combined_active.GetNumBonds()

    macro_cycles = macrocycle_candidates(combined_active)
    max_macro_ring = float(max((len(c) for c in macro_cycles), default=0))

    n_rot = float(Descriptors.NumRotatableBonds(combined_active))
    frac_rot = n_rot / float(max(n_heavy_bonds, 1))
    try:
        topo_phi = float(rdMolDescriptors.CalcPhi(combined_active))
        if not math.isfinite(topo_phi):
            topo_phi = 0.0
    except Exception:
        topo_phi = 0.0

    # PEOE_VSA & Gasteiger partial charges on explicit-H active species
    q_min = q_max = q_pos_sum = q_neg_sum = np.nan
    peoe_polar_frac = peoe_hydrophobic_frac = np.nan
    mh_charge = Chem.AddHs(combined_active)
    gasteiger_ok = False
    try:
        AllChem.ComputeGasteigerCharges(mh_charge)
        qs = np.array(
            [float(a.GetProp("_GasteigerCharge")) for a in mh_charge.GetAtoms()],
            dtype=np.float64,
        )
        if np.all(np.isfinite(qs)):
            gasteiger_ok = True
            q_min = float(np.min(qs))
            q_max = float(np.max(qs))
            q_pos_sum = float(np.sum(qs[qs > 0.0]))
            q_neg_sum = float(np.sum(qs[qs < 0.0]))
            vsa = np.array(rdMolDescriptors.PEOE_VSA_(combined_active), dtype=np.float64)
            tot_vsa = float(np.sum(vsa))
            if np.all(np.isfinite(vsa)) and tot_vsa > 1e-8:
                hydro_vsa = float(np.sum(vsa[5:9]))
                polar_vsa = float(np.sum(vsa[:5]) + np.sum(vsa[9:]))
                peoe_hydrophobic_frac = hydro_vsa / tot_vsa
                peoe_polar_frac = polar_vsa / tot_vsa
    except Exception:
        gasteiger_ok = False

    # 3D Conformer generation & steric/electrostatic 3D geometry
    vol_3d = labute_asa = rg_3d = L1_3d = L2_3d = L3_3d = np.nan
    asphericity_3d = spherocity_3d = npr1_3d = npr2_3d = np.nan
    pore_diam_3d = 0.0
    dipole_3d = np.nan

    if len(active_frags) == 1:
        mh, cid, embed_status, ff_used = embed_and_relax_single(active_frags[0])
        if cid >= 0:
            vol_3d = float(AllChem.ComputeMolVolume(mh, cid, gridSpacing=0.2))
            labute_asa = float(rdMolDescriptors.CalcLabuteASA(mh))
            pos = mh.GetConformer(cid).GetPositions()
            rvdw_all = np.array(
                [pt.GetRvdw(a.GetAtomicNum()) for a in mh.GetAtoms()], dtype=np.float64
            )
            if mh.GetNumAtoms() == 1:
                r0 = float(rvdw_all[0])
                rg_3d = math.sqrt(0.6) * r0
                L1_3d = L2_3d = L3_3d = 2.0 * r0
                asphericity_3d = 0.0
                spherocity_3d = 1.0
                npr1_3d = 1.0
                npr2_3d = 1.0
            else:
                centered = pos - pos.mean(axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                proj = centered @ vt.T
                if proj.shape[1] < 3:
                    pad = np.zeros((proj.shape[0], 3), dtype=np.float64)
                    pad[:, : proj.shape[1]] = proj
                    proj = pad
                extents = np.max(proj + rvdw_all[:, None], axis=0) - np.min(
                    proj - rvdw_all[:, None], axis=0
                )
                ext_sorted = np.sort(extents)[::-1]
                L1_3d, L2_3d, L3_3d = (
                    float(ext_sorted[0]),
                    float(ext_sorted[1]),
                    float(ext_sorted[2]),
                )
                rg_3d = float(Descriptors3D.RadiusOfGyration(mh, confId=cid))
                asphericity_3d = float(Descriptors3D.Asphericity(mh, confId=cid))
                spherocity_3d = float(Descriptors3D.SpherocityIndex(mh, confId=cid))
                npr1_3d = float(Descriptors3D.NPR1(mh, confId=cid))
                npr2_3d = float(Descriptors3D.NPR2(mh, confId=cid))

            if macro_cycles:
                best_c = max(macro_cycles, key=len)
                c_pos = pos[best_c]
                cent = c_pos.mean(axis=0)
                rvdw_c = np.array(
                    [
                        pt.GetRvdw(active_frags[0].GetAtomWithIdx(i).GetAtomicNum())
                        for i in best_c
                    ],
                    dtype=np.float64,
                )
                r_pore = max(
                    float(np.mean(np.linalg.norm(c_pos - cent, axis=1) - rvdw_c)), 0.0
                )
                pore_diam_3d = 2.0 * r_pore

            if gasteiger_ok:
                AllChem.ComputeGasteigerCharges(mh)
                qs_3d = np.array(
                    [float(a.GetProp("_GasteigerCharge")) for a in mh.GetAtoms()],
                    dtype=np.float64,
                )
                if np.all(np.isfinite(qs_3d)):
                    c_pos_all = pos - pos.mean(axis=0, keepdims=True)
                    dip_vec = np.sum(qs_3d[:, None] * c_pos_all, axis=0)
                    dipole_3d = float(np.linalg.norm(dip_vec))
    else:
        # Multi-fragment coordination assembly (e.g., disconnected metallocene / Ru(bpy)3):
        # Sum additive fragment 3D volumes and surface areas; derive globular equivalent radii.
        frag_vols, frag_asas, statuses, ffs = [], [], [], []
        all_ok = True
        for f in active_frags:
            mhf, cidf, stf, fff = embed_and_relax_single(f)
            statuses.append(stf)
            ffs.append(fff)
            if cidf < 0:
                all_ok = False
                break
            frag_vols.append(float(AllChem.ComputeMolVolume(mhf, cidf, gridSpacing=0.2)))
            frag_asas.append(float(rdMolDescriptors.CalcLabuteASA(mhf)))
        embed_status = "multi_frag_etkdgv3" if all_ok else "failed"
        ff_used = "+".join(sorted(set(ffs))) if all_ok else "none"
        if all_ok:
            vol_3d = float(sum(frag_vols))
            labute_asa = float(sum(frag_asas))
            r_eq = (3.0 * vol_3d / (4.0 * math.pi)) ** (1.0 / 3.0)
            rg_3d = math.sqrt(0.6) * r_eq
            L1_3d = 2.25 * r_eq
            L2_3d = 2.00 * r_eq
            L3_3d = 1.80 * r_eq
            asphericity_3d = 0.05
            spherocity_3d = 0.75
            npr1_3d = 0.80
            npr2_3d = 0.90
            if gasteiger_ok:
                dipole_3d = 0.0

    leg_ok, leg_vals = compute_legacy_guest_d3(raw_smiles)

    row: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "raw_smiles": raw_smiles,
        "active_smiles": active_smiles,
        "n_frags_raw": len(Chem.GetMolFrags(raw_mol)),
        "n_frags_active": len(active_frags),
        "n_heavy_active": int(n_heavy),
        "formal_charge_active": int(Chem.GetFormalCharge(combined_active)),
        "embed_status": embed_status,
        "force_field": ff_used,
        "gasteiger_ok": bool(gasteiger_ok),
        "vol_3d": vol_3d,
        "labute_asa": labute_asa,
        "rg_3d": rg_3d,
        "L1_3d": L1_3d,
        "L2_3d": L2_3d,
        "L3_3d": L3_3d,
        "asphericity_3d": asphericity_3d,
        "spherocity_3d": spherocity_3d,
        "npr1_3d": npr1_3d,
        "npr2_3d": npr2_3d,
        "pore_diam_3d": float(pore_diam_3d) if math.isfinite(pore_diam_3d) else np.nan,
        "q_min": q_min,
        "q_max": q_max,
        "q_pos_sum": q_pos_sum,
        "q_neg_sum": q_neg_sum,
        "dipole_3d": dipole_3d,
        "peoe_polar_frac": peoe_polar_frac,
        "peoe_hydrophobic_frac": peoe_hydrophobic_frac,
        "max_macrocycle_ring_size": max_macro_ring,
        "frac_rot_nonring_bonds": frac_rot,
        "topo_flex_phi": topo_phi,
        "legacy_g3_ok": bool(leg_ok),
    }
    for cname, v in zip(LEGACY_D3_COLS, leg_vals):
        row["legacy_" + cname] = float(v)
    return row


def build_or_load_mol3d_ledger(
    all_smiles: list[str], max_workers: int
) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ledger_path = RESULTS_DIR / "mol3d_conformer_ledger.parquet"
    uniq_smiles = sorted(set(all_smiles))
    if ledger_path.exists():
        df_led = pd.read_parquet(ledger_path)
        if (not (df_led["schema_version"] == LEDGER_SCHEMA_VERSION).all()
                or df_led["raw_smiles"].duplicated().any()
                or set(uniq_smiles) != set(df_led["raw_smiles"])):
            raise ValueError("3D ledger schema or molecule coverage differs from frozen inputs")
        descriptors = df_led[MOL3D_COLS + ["legacy_" + c for c in LEGACY_D3_COLS]]
        ok = df_led["embed_status"].ne("failed")
        if (np.isinf(descriptors.to_numpy()).any()
                or not np.isfinite(df_led.loc[ok, MOL3D_COLS[:11]]).all().all()
                or (df_led.loc[ok, "vol_3d"] <= 0).any()
                or df_led.loc[~ok, "vol_3d"].notna().any()
                or not np.isfinite(df_led.loc[df_led["legacy_g3_ok"], descriptors.columns[-10:]]).all().all()):
            raise ValueError("3D ledger contains invalid descriptors or inconsistent embed flags")
        print(f"[Stage 1] Validated and reused {ledger_path.name} ({len(df_led)} molecules)", flush=True)
        return df_led

    print(
        f"[Stage 1] Generating deterministic RDKit 3D conformers & descriptors for {len(uniq_smiles)} unique molecules (max_workers={max_workers})...",
        flush=True,
    )
    t0 = time.perf_counter()
    ordered_smiles = sorted(uniq_smiles, key=len, reverse=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(compute_mol3d_worker, smi) for smi in ordered_smiles]
        for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            rows.append(fut.result())
            if idx_done % 300 == 0 or idx_done == len(ordered_smiles):
                print(
                    f"  3D conformers {idx_done:4d}/{len(ordered_smiles)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    df_led = pd.DataFrame(rows).sort_values("raw_smiles").reset_index(drop=True)
    tmp_path = ledger_path.with_suffix(".tmp.parquet")
    df_led.to_parquet(tmp_path, index=False)
    tmp_path.replace(ledger_path)
    dt = time.perf_counter() - t0
    ok_cnt = int((df_led["embed_status"] != "failed").sum())
    gast_cnt = int(df_led["gasteiger_ok"].sum())
    print(
        f"[Stage 1] Saved {ledger_path.name} in {dt:.1f}s: 3D embedded {ok_cnt}/{len(df_led)}, Gasteiger finite {gast_cnt}/{len(df_led)}.",
        flush=True,
    )
    return df_led


def compute_pair3d_interactions(H3: np.ndarray, G3: np.ndarray) -> np.ndarray:
    """Compute 23 explicit 3D host-guest steric, Rebek-packing, electrostatic & rigidity complementarity terms.

    Must be called AFTER strict fold-locked median imputation on H3 and G3.
    """
    c = {name: i for i, name in enumerate(MOL3D_COLS)}

    Vh = np.maximum(H3[:, c["vol_3d"]], 1.0)
    Vg = np.maximum(G3[:, c["vol_3d"]], 0.5)
    ASAh = np.maximum(H3[:, c["labute_asa"]], 1.0)
    ASAg = np.maximum(G3[:, c["labute_asa"]], 1.0)
    Rgh = np.maximum(H3[:, c["rg_3d"]], 0.5)
    Rgg = np.maximum(G3[:, c["rg_3d"]], 0.25)

    L1h = np.maximum(H3[:, c["L1_3d"]], 0.5)
    L2h = np.maximum(H3[:, c["L2_3d"]], 0.5)
    L3h = np.maximum(H3[:, c["L3_3d"]], 0.5)
    L1g = np.maximum(G3[:, c["L1_3d"]], 0.5)
    L2g = np.maximum(G3[:, c["L2_3d"]], 0.5)
    L3g = np.maximum(G3[:, c["L3_3d"]], 0.5)

    Dpore = H3[:, c["pore_diam_3d"]]
    Vcav_cyl = (math.pi / 4.0) * (Dpore ** 2) * L3h
    Vcav = np.maximum(np.maximum(Vcav_cyl, 0.22 * Vh), 10.0)

    vol_ratio_vh = Vg / Vh
    rebek_dev_vh = np.abs(vol_ratio_vh - 0.55)
    vol_ratio_vcav = Vg / Vcav
    rebek_dev_vcav = np.abs(vol_ratio_vcav - 0.55)

    cross_fit_L2 = L2g / L2h
    cross_fit_L3 = L3g / L3h
    cross_fit_L1 = L1g / L1h
    cross_area_ratio = (L2g * L3g) / np.maximum(L2h * L3h, 0.25)

    eff_pore_2 = np.maximum(np.where(Dpore > 1.5, Dpore, 0.55 * L2h), 1.0)
    eff_pore_3 = np.maximum(np.where(Dpore > 1.5, Dpore, 0.55 * L3h), 1.0)
    pore_clearance_L2 = L2g / eff_pore_2
    pore_clearance_L3 = L3g / eff_pore_3

    rg_ratio = Rgg / Rgh
    shape_asph_diff = np.abs(H3[:, c["asphericity_3d"]] - G3[:, c["asphericity_3d"]])
    shape_sphero_prod = H3[:, c["spherocity_3d"]] * G3[:, c["spherocity_3d"]]

    elec_portal_hmin_gmax = H3[:, c["q_min"]] * G3[:, c["q_max"]]
    elec_portal_hmax_gmin = H3[:, c["q_max"]] * G3[:, c["q_min"]]
    length_scale = np.maximum((Vh * Vg) ** (1.0 / 3.0), 1.0)
    elec_sum_complement = (
        H3[:, c["q_neg_sum"]] * G3[:, c["q_pos_sum"]]
        + H3[:, c["q_pos_sum"]] * G3[:, c["q_neg_sum"]]
    ) / length_scale
    dipole_prod_norm = (H3[:, c["dipole_3d"]] * G3[:, c["dipole_3d"]]) / length_scale

    f_hyd_h = H3[:, c["peoe_hydrophobic_frac"]]
    f_hyd_g = G3[:, c["peoe_hydrophobic_frac"]]
    f_pol_h = H3[:, c["peoe_polar_frac"]]
    f_pol_g = G3[:, c["peoe_polar_frac"]]

    hydrophobic_frac_prod = f_hyd_h * f_hyd_g
    hydrophobic_buriable_asa = np.minimum(f_hyd_h * ASAh, f_hyd_g * ASAg)
    guest_hydrophobic_burial_frac = hydrophobic_buriable_asa / ASAg
    polar_frac_abs_diff = np.abs(f_pol_h - f_pol_g)
    polar_apolar_cross_mismatch = f_pol_h * f_hyd_g + f_hyd_h * f_pol_g

    is_macro_h = (H3[:, c["max_macrocycle_ring_size"]] >= 12.0).astype(np.float32)
    preorg_minus_guest_rot = (
        is_macro_h * (1.0 - H3[:, c["frac_rot_nonring_bonds"]])
        - G3[:, c["frac_rot_nonring_bonds"]]
    )

    P3 = np.column_stack(
        [
            vol_ratio_vh,
            rebek_dev_vh,
            vol_ratio_vcav,
            rebek_dev_vcav,
            cross_fit_L2,
            cross_fit_L3,
            cross_fit_L1,
            cross_area_ratio,
            pore_clearance_L2,
            pore_clearance_L3,
            rg_ratio,
            shape_asph_diff,
            shape_sphero_prod,
            elec_portal_hmin_gmax,
            elec_portal_hmax_gmin,
            elec_sum_complement,
            dipole_prod_norm,
            hydrophobic_frac_prod,
            hydrophobic_buriable_asa,
            guest_hydrophobic_burial_frac,
            polar_frac_abs_diff,
            polar_apolar_cross_mismatch,
            preorg_minus_guest_rot,
        ]
    ).astype(np.float32)
    assert P3.shape[1] == len(PAIR3D_INTER_COLS)
    return P3


def get_feature_names_by_kind(pair2d_cols: list[str]) -> dict[str, list[str]]:
    h3_names = [f"host_{col}" for col in MOL3D_COLS]
    g3_names = [f"guest_{col}" for col in MOL3D_COLS]
    full_names = pair2d_cols + h3_names + g3_names + PAIR3D_INTER_COLS

    inter_h_keep = [
        "pore_diam_3d",
        "q_min",
        "q_max",
        "peoe_hydrophobic_frac",
        "max_macrocycle_ring_size",
        "frac_rot_nonring_bonds",
    ]
    inter_names = (
        pair2d_cols
        + [f"host_{col}" for col in inter_h_keep]
        + PAIR3D_INTER_COLS
    )

    sf_2d_idx = list(range(11, 22)) + [23, 25, 26, 28]
    sf_h_keep = [
        "asphericity_3d",
        "spherocity_3d",
        "npr1_3d",
        "npr2_3d",
        "q_min",
        "q_max",
        "peoe_polar_frac",
        "peoe_hydrophobic_frac",
        "frac_rot_nonring_bonds",
    ]
    sf_p3_keep = [col for col in PAIR3D_INTER_COLS if col != "hydrophobic_buriable_asa"]
    scalefree_names = (
        [pair2d_cols[i] for i in sf_2d_idx]
        + [f"host_{col}" for col in sf_h_keep]
        + ["host_is_macrocycle"]
        + g3_names
        + sf_p3_keep
    )
    return {
        "full": full_names,
        "inter": inter_names,
        "scalefree": scalefree_names,
        "proxy": pair2d_cols
        + [f"{role}_2d_{name}" for role in ("host", "guest") for name in PROXY_MOLS]
        + PROXY_INTER,
    }


def build_fold_locked_matrices(
    X_pair_fit: np.ndarray,
    H3_fit_raw: np.ndarray,
    G3_fit_raw: np.ndarray,
    H3_unique_train: np.ndarray,
    G3_unique_train: np.ndarray,
    X_pair_eval: np.ndarray,
    H3_eval_raw: np.ndarray,
    G3_eval_raw: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute strict fold-locked median imputation from unique training hosts/guests, then assemble matrices."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med_H = np.nanmedian(H3_unique_train, axis=0)
        med_G = np.nanmedian(G3_unique_train, axis=0)
    med_H = np.where(np.isfinite(med_H), med_H, 0.0).astype(np.float32)
    med_G = np.where(np.isfinite(med_G), med_G, 0.0).astype(np.float32)

    def _impute_and_build(
        Xp: np.ndarray, Hr: np.ndarray, Gr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H_imp = np.where(np.isfinite(Hr), Hr, med_H[None, :]).astype(np.float32)
        G_imp = np.where(np.isfinite(Gr), Gr, med_G[None, :]).astype(np.float32)
        P3 = compute_pair3d_interactions(H_imp, G_imp)

        X_full = np.hstack([Xp, H_imp, G_imp, P3]).astype(np.float32)

        c = {name: i for i, name in enumerate(MOL3D_COLS)}
        inter_h_idx = [
            c["pore_diam_3d"],
            c["q_min"],
            c["q_max"],
            c["peoe_hydrophobic_frac"],
            c["max_macrocycle_ring_size"],
            c["frac_rot_nonring_bonds"],
        ]
        X_inter = np.hstack([Xp, H_imp[:, inter_h_idx], P3]).astype(np.float32)

        sf_2d_idx = list(range(11, 22)) + [23, 25, 26, 28]
        sf_h_idx = [
            c["asphericity_3d"],
            c["spherocity_3d"],
            c["npr1_3d"],
            c["npr2_3d"],
            c["q_min"],
            c["q_max"],
            c["peoe_polar_frac"],
            c["peoe_hydrophobic_frac"],
            c["frac_rot_nonring_bonds"],
        ]
        is_macro = (
            H_imp[:, [c["max_macrocycle_ring_size"]]] >= 12.0
        ).astype(np.float32)
        p3_sf_idx = [
            i
            for i, col in enumerate(PAIR3D_INTER_COLS)
            if col != "hydrophobic_buriable_asa"
        ]
        X_sf = np.hstack(
            [Xp[:, sf_2d_idx], H_imp[:, sf_h_idx], is_macro, G_imp, P3[:, p3_sf_idx]]
        ).astype(np.float32)
        return X_full, X_inter, X_sf

    Xf_tr, Xi_tr, Xs_tr = _impute_and_build(X_pair_fit, H3_fit_raw, G3_fit_raw)
    Xf_te, Xi_te, Xs_te = _impute_and_build(X_pair_eval, H3_eval_raw, G3_eval_raw)
    return {
        "full": (Xf_tr, Xf_te),
        "inter": (Xi_tr, Xi_te),
        "scalefree": (Xs_tr, Xs_te),
    }


def build_2d_proxy_descriptors(df_led: pd.DataFrame) -> pd.DataFrame:
    """Use active molecular graphs and ledger fields computed before embedding."""
    graph = df_led.set_index("raw_smiles")
    graph = graph[["active_smiles"] + PROXY_MOLS[2:]].copy()
    area_and_mr = {}
    for smi in graph["active_smiles"].unique():
        mol = Chem.MolFromSmiles(smi)
        fragments = Chem.GetMolFrags(mol, asMols=True)
        area_and_mr[smi] = (
            sum(rdMolDescriptors.CalcLabuteASA(Chem.AddHs(f)) for f in fragments),
            float(Descriptors.MolMR(mol)),
        )
    graph[["labute_asa", "mol_mr"]] = [area_and_mr[s] for s in graph["active_smiles"]]
    return graph[PROXY_MOLS]


def build_proxy_matrix(
    X_pair: np.ndarray,
    host: np.ndarray,
    guest: np.ndarray,
    train_hosts: np.ndarray,
    train_guests: np.ndarray,
) -> np.ndarray:
    """Build a coordinate-free RF input, with independent train-only entity medians."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        host_med = np.nanmedian(train_hosts, axis=0)
        guest_med = np.nanmedian(train_guests, axis=0)
    host_med = np.where(np.isfinite(host_med), host_med, 0.0)
    guest_med = np.where(np.isfinite(guest_med), guest_med, 0.0)
    H = np.where(np.isfinite(host), host, host_med)
    G = np.where(np.isfinite(guest), guest, guest_med)
    c = {name: i for i, name in enumerate(PROXY_MOLS)}
    h_polar, g_polar = H[:, c["peoe_polar_frac"]], G[:, c["peoe_polar_frac"]]
    h_apolar, g_apolar = H[:, c["peoe_hydrophobic_frac"]], G[:, c["peoe_hydrophobic_frac"]]
    X_inter = np.column_stack(
        [
            G[:, c["labute_asa"]] / np.maximum(H[:, c["labute_asa"]], 1e-6),
            G[:, c["mol_mr"]] / np.maximum(H[:, c["mol_mr"]], 1e-6),
            -H[:, c["q_min"]] * G[:, c["q_max"]],
            -H[:, c["q_max"]] * G[:, c["q_min"]],
            -H[:, c["q_neg_sum"]] * G[:, c["q_pos_sum"]]
            - H[:, c["q_pos_sum"]] * G[:, c["q_neg_sum"]],
            h_apolar * g_apolar,
            np.abs(h_polar - g_polar),
            h_polar * g_apolar + h_apolar * g_polar,
            H[:, c["max_macrocycle_ring_size"]] - X_pair[:, 16],
        ]
    )
    return np.hstack([X_pair, H, G, X_inter]).astype(np.float32)


def model_to_feature_kind(model_name: str) -> str:
    if model_name == PROXY_MODEL:
        return "proxy"
    if model_name in ("3D_FullComp_RF", "3D_FullComp_LGBM", "3D_FullComp_XGB"):
        return "full"
    if model_name == "3D_InterComp_RF":
        return "inter"
    if model_name == "3D_ScaleFreeComp_RF":
        return "scalefree"
    raise ValueError(f"Unknown 3D Complementarity model: {model_name}")


def get_hpo_grids() -> dict[str, list[dict[str, Any]]]:
    rf_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 0.33, 0.6]
        for msl in [1, 2]
        for md in [None, 12]
    ]
    xgb_grid = [
        {
            "n_estimators": 300,
            "max_depth": md,
            "learning_rate": lr,
            "reg_lambda": reg,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
        }
        for md in [3, 5, 7]
        for lr in [0.04, 0.08]
        for reg in [1.0, 10.0]
    ]
    lgb_grid = [
        {
            "n_estimators": 300,
            "num_leaves": nl,
            "learning_rate": lr,
            "min_child_samples": mcs,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "subsample_freq": 1,
            "reg_lambda": 1.0,
            "force_col_wise": True,
        }
        for nl in [15, 31, 63]
        for lr in [0.04, 0.08]
        for mcs in [10, 25]
    ]
    return {
        "3D_FullComp_RF": rf_grid,
        "3D_InterComp_RF": rf_grid,
        "3D_ScaleFreeComp_RF": rf_grid,
        "3D_FullComp_LGBM": lgb_grid,
        "3D_FullComp_XGB": xgb_grid,
        "3D_pair_RF": rf_grid,
        "PAIR_RF": rf_grid,
        PROXY_MODEL: rf_grid,
    }


def fit_predict_single(
    model_name: str,
    cfg: dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if model_name.endswith("_RF"):
        est = RandomForestRegressor(random_state=seed, n_jobs=1, **cfg)
        est.fit(X_tr, y_tr)
        return est.predict(X_te).astype(np.float64), est.feature_importances_.astype(np.float64)
    if model_name.endswith("_XGB"):
        import xgboost as xgb

        est = xgb.XGBRegressor(
            tree_method="hist", random_state=seed, n_jobs=1, verbosity=0, **cfg
        )
        est.fit(X_tr, y_tr)
        return est.predict(X_te).astype(np.float64), est.feature_importances_.astype(np.float64)
    if model_name.endswith("_LGBM"):
        import lightgbm as lgb

        est = lgb.LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1, **cfg)
        est.fit(X_tr, y_tr)
        fi = est.feature_importances_.astype(np.float64)
        fi = fi / max(float(np.sum(fi)), 1.0)
        return est.predict(X_te).astype(np.float64), fi
    raise ValueError(f"Unsupported model: {model_name}")


def select_tree_config(
    model: str,
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    grid: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    best_cfg, best_mse = grid[0], math.inf
    n_validation = sum(len(yv) for _, _, _, yv in folds)
    if not n_validation:
        raise ValueError(f"No inner validation rows for {model}")
    for cfg in grid:
        sse = 0.0
        for Xf, Xv, yf, yv in folds:
            if len(yv):
                pred, _ = fit_predict_single(model, cfg, Xf, yf, Xv, seed=0)
                sse += float(np.sum((yv - pred) ** 2))
        mse = sse / n_validation
        if mse < best_mse:
            best_mse, best_cfg = mse, cfg
    return best_cfg, best_mse


def greedy_balanced_group_bins(keys: np.ndarray, K: int) -> np.ndarray:
    uniq, counts = np.unique(keys, return_counts=True)
    order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), str(uniq[i])))
    bin_totals = [0] * K
    key_to_bin: dict[Any, int] = {}
    for idx in order:
        b = int(np.argmin(bin_totals))
        key_to_bin[uniq[idx]] = b
        bin_totals[b] += int(counts[idx])
    return np.array([key_to_bin[k] for k in keys], dtype=np.int64)


def build_task_matched_inner_splits(
    regime: str, tr: np.ndarray, ch: np.ndarray, cg: np.ndarray, K: int = INNER_K
) -> list[tuple[np.ndarray, np.ndarray]]:
    if regime == "double_cold":
        hb = greedy_balanced_group_bins(ch[tr], K)
        gb = greedy_balanced_group_bins(cg[tr], K)
        out = []
        for k in range(K):
            val_mask = (hb == k) & (gb == k)
            fit_mask = (hb != k) & (gb != k)
            in_fit, in_val = tr[fit_mask], tr[val_mask]
            assert len(set(ch[in_fit]) & set(ch[in_val])) == 0
            assert len(set(cg[in_fit]) & set(cg[in_val])) == 0
            out.append((in_fit, in_val))
        return out
    if regime in ("host_cold", "family_cold"):
        hb = greedy_balanced_group_bins(ch[tr], K)
        out = []
        for k in range(K):
            in_fit, in_val = tr[hb != k], tr[hb == k]
            assert len(set(ch[in_fit]) & set(ch[in_val])) == 0
            out.append((in_fit, in_val))
        return out
    if regime == "guest_cold":
        gb = greedy_balanced_group_bins(cg[tr], K)
        out = []
        for k in range(K):
            in_fit, in_val = tr[gb != k], tr[gb == k]
            assert len(set(cg[in_fit]) & set(cg[in_val])) == 0
            out.append((in_fit, in_val))
        return out
    if regime == "row_random":
        kf = KFold(n_splits=K, shuffle=True, random_state=0)
        return [(tr[f], tr[v]) for f, v in kf.split(tr)]
    raise ValueError(f"Unknown regime: {regime}")


def load_suprabench_and_splits(df_led: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cond = pd.read_csv(SCRUB_ROOT / "data/clean/suprabench_bap_clean_cond.csv")
    tab = np.load(SCRUB_ROOT / "data/canonical_cpu/features/tabular_features.npz", allow_pickle=True)
    schema = json.loads(
        (SCRUB_ROOT / "data/canonical_cpu/features/feature_schema.json").read_text(encoding="utf-8")
    )
    led_g3 = pd.read_csv(
        SCRUB_ROOT / "data/canonical_cpu/features/guest_3d_ledger.tsv", sep="\t"
    )
    hc_folds = pd.read_csv(SCRUB_ROOT / "data/canonical_cpu/folds/folds_host_canonical.csv")
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][
            ["row_index", "canonical_host_sha256", "canonical_guest_sha256"]
        ]
        .drop_duplicates("row_index")
        .sort_values("row_index")
    )
    assert len(row_keys) == 2383 and (row_keys["row_index"].values == np.arange(2383)).all()

    uh = [str(s) for s in tab["unique_host_smiles"]]
    ug = [str(s) for s in tab["unique_guest_smiles"]]
    led_idx = df_led.set_index("raw_smiles")
    H3_unique = led_idx.loc[uh, MOL3D_COLS].to_numpy(dtype=np.float32)
    G3_unique = led_idx.loc[ug, MOL3D_COLS].to_numpy(dtype=np.float32)

    data: dict[str, Any] = {
        "cond": cond,
        "pair2d_cols": schema["feature_schema"]["pair_descriptor_columns"],
        "y": tab["y"].astype(np.float64),
        "host_index": tab["host_index"].astype(np.int64),
        "guest_index": tab["guest_index"].astype(np.int64),
        "unique_host_smiles": uh,
        "unique_guest_smiles": ug,
        "ch": row_keys["canonical_host_sha256"].to_numpy(),
        "cg": row_keys["canonical_guest_sha256"].to_numpy(),
        "family": cond["family"].to_numpy(),
        "X_pair": tab["X_pair"].astype(np.float32),
        "H3_unique": H3_unique,
        "G3_unique": G3_unique,
        "g3_legacy_ok": (led_g3["embedding_status"].values == "embedded"),
        "g3_legacy_raw": led_g3[LEGACY_D3_COLS].to_numpy(dtype=np.float32),
    }

    splits: list[dict[str, Any]] = []
    for reg_name, csv_name, prefix in [
        ("host_cold", "folds_host_canonical.csv", "fold"),
        ("guest_cold", "folds_guest_canonical.csv", "fold"),
        ("double_cold", "folds_double_canonical.csv", "seed"),
    ]:
        df_f = pd.read_csv(SCRUB_ROOT / "data/canonical_cpu/folds" / csv_name)
        for fi in sorted(df_f["fold_index"].unique()):
            sub = df_f[df_f["fold_index"] == fi]
            tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
            te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
            splits.append(
                {
                    "regime": reg_name,
                    "fold_id": f"{reg_name}/{prefix}_{fi}",
                    "fold_index": int(fi),
                    "train": tr,
                    "test": te,
                }
            )

    fam = data["family"]
    ch = data["ch"]
    for fi, f in enumerate(ALL_FAMILIES):
        te = np.where(fam == f)[0].astype(np.int64)
        te_ch = set(ch[te])
        tr = np.array(
            [i for i in range(len(fam)) if fam[i] != f and ch[i] not in te_ch],
            dtype=np.int64,
        )
        assert len(set(ch[tr]) & set(ch[te])) == 0
        splits.append(
            {
                "regime": "family_cold",
                "fold_id": f"family_cold/{f}",
                "fold_index": int(fi),
                "family_raw": f,
                "family_display": FAMILY_DISPLAY[f],
                "train": tr,
                "test": te,
            }
        )

    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for fi, (tr, te) in enumerate(kf.split(np.arange(len(fam)))):
        splits.append(
            {
                "regime": "row_random",
                "fold_id": f"row_random/fold_{fi}",
                "fold_index": int(fi),
                "train": np.sort(tr.astype(np.int64)),
                "test": np.sort(te.astype(np.int64)),
            }
        )
    assert len(splits) == 35
    return data, splits


def evaluate_outer_fold_worker(job: dict[str, Any]) -> dict[str, Any]:
    sp = job["split"]
    regime = sp["regime"]
    fold_id = sp["fold_id"]
    tr: np.ndarray = sp["train"]
    te: np.ndarray = sp["test"]
    y: np.ndarray = job["y"]
    hi: np.ndarray = job["host_index"]
    gi: np.ndarray = job["guest_index"]
    ch: np.ndarray = job["ch"]
    cg: np.ndarray = job["cg"]
    X_pair: np.ndarray = job["X_pair"]
    host: np.ndarray = job["host_descriptors"]
    guest: np.ndarray = job["guest_descriptors"]
    ms_te: np.ndarray = job["max_pair_sim_te"]
    fam_te: np.ndarray = job["family_raw_te"]
    models = job["models"]

    inner = build_task_matched_inner_splits(regime, tr, ch, cg, INNER_K)
    grids = get_hpo_grids()

    def fold_matrices(fit: np.ndarray, val: np.ndarray):
        h_train = host[np.unique(hi[fit])]
        g_train = guest[np.unique(gi[fit])]
        h_fit, g_fit = host[hi[fit]], guest[gi[fit]]
        h_val, g_val = host[hi[val]], guest[gi[val]]
        if models == [PROXY_MODEL]:
            return {
                "proxy": (
                    build_proxy_matrix(X_pair[fit], h_fit, g_fit, h_train, g_train),
                    build_proxy_matrix(X_pair[val], h_val, g_val, h_train, g_train),
                )
            }
        return build_fold_locked_matrices(
            X_pair[fit], h_fit, g_fit, h_train, g_train, X_pair[val], h_val, g_val,
        )

    inner_mats = [(fold_matrices(fit, val), y[fit], y[val]) for fit, val in inner]
    outer_mats = fold_matrices(tr, te)
    pred_rows = []
    hpo_rows = []

    for mname in models:
        fkind = model_to_feature_kind(mname)
        validation = [(*mats[fkind], yf, yv) for mats, yf, yv in inner_mats]
        best_cfg, best_mse = select_tree_config(mname, validation, grids[mname])

        hpo_rows.append(
            {
                "regime": regime,
                "fold_id": fold_id,
                "model": mname,
                "selected_config": json.dumps(best_cfg, sort_keys=True),
                "inner_pooled_mse": best_mse,
                "n_features": int(outer_mats[fkind][0].shape[1]),
            }
        )

        X_tr_full, X_te_full = outer_mats[fkind]
        for s in SEEDS:
            p_te, _ = fit_predict_single(
                mname, best_cfg, X_tr_full, y[tr], X_te_full, seed=s
            )
            pred_rows.append(
                pd.DataFrame(
                    {
                        "regime": regime,
                        "fold_id": fold_id,
                        "fold_index": sp["fold_index"],
                        "model": mname,
                        "seed": s,
                        "row_index": te,
                        "host_id": hi[te],
                        "guest_id": gi[te],
                        "canonical_host_sha256": ch[te],
                        "canonical_guest_sha256": cg[te],
                        "y_true": y[te],
                        "y_pred": p_te,
                        "max_pair_sim": ms_te,
                        "family_raw": fam_te,
                        "family_display": [FAMILY_DISPLAY[f] for f in fam_te],
                    }
                )
            )
    return {
        "preds": pd.concat(pred_rows, ignore_index=True),
        "hpo": hpo_rows,
    }


def build_2d_pair_features_from_smiles(
    h_smi: list[str], g_smi: list[str]
) -> np.ndarray:
    desc_fns = [
        Descriptors.MolWt,
        Descriptors.MolLogP,
        Descriptors.TPSA,
        Descriptors.NumHDonors,
        Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds,
        rdMolDescriptors.CalcNumRings,
        rdMolDescriptors.CalcNumAromaticRings,
        Descriptors.FractionCSP3,
        lambda m: m.GetNumHeavyAtoms(),
        Chem.GetFormalCharge,
    ]

    def _dvec(s: str) -> np.ndarray:
        m = Chem.MolFromSmiles(s)
        return np.array([float(fn(m)) for fn in desc_fns], dtype=np.float32)

    def _sdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)

    descriptors = {s: _dvec(s) for s in dict.fromkeys(h_smi + g_smi)}
    H = np.vstack([descriptors[s] for s in h_smi])
    G = np.vstack([descriptors[s] for s in g_smi])
    P = np.column_stack(
        [
            H[:, 0] + G[:, 0],
            _sdiv(G[:, 0], H[:, 0]),
            H[:, 9] - G[:, 9],
            _sdiv(G[:, 9], H[:, 9]),
            H[:, 10] * G[:, 10],
            H[:, 10] + G[:, 10],
            np.abs(H[:, 2] - G[:, 2]),
            H[:, 3] + G[:, 4],
            H[:, 4] + G[:, 3],
            H[:, 1] + G[:, 1],
        ]
    ).astype(np.float32)
    return np.hstack([H, G, P]).astype(np.float32)


def expected_prediction_rows(
    data: dict[str, Any], splits: list[dict[str, Any]], similarity: pd.Series,
) -> pd.DataFrame:
    parts = []
    for sp in splits:
        te, fold = sp["test"], sp["fold_id"]
        parts.append(pd.DataFrame({
            "regime": sp["regime"], "fold_id": fold, "fold_index": sp["fold_index"],
            "row_index": te, "host_id": data["host_index"][te], "guest_id": data["guest_index"][te],
            "canonical_host_sha256": data["ch"][te], "canonical_guest_sha256": data["cg"][te],
            "y_true": data["y"][te], "max_pair_sim": similarity.loc[fold].loc[te].to_numpy(),
            "family_raw": data["family"][te],
            "family_display": [FAMILY_DISPLAY[f] for f in data["family"][te]],
        }))
    return pd.concat(parts).sort_values(["fold_id", "row_index"]).reset_index(drop=True)


def validate_prediction_cache(
    predictions: pd.DataFrame, hpo: pd.DataFrame, models: list[str],
    expected: pd.DataFrame, feature_names: dict[str, list[str]],
) -> None:
    cols = list(expected.columns)
    key = ["fold_id", "row_index"]
    expected_groups = {(m, s) for m in models for s in SEEDS}
    groups = predictions.groupby(["model", "seed"], sort=False)
    if set(groups.groups) != expected_groups or not np.isfinite(predictions["y_pred"]).all():
        raise ValueError("Prediction cache has missing model seeds or nonfinite predictions")
    for group_key, group in groups:
        actual = group.sort_values(key)[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True, obj=str(group_key))
    fold_cols = ["regime", "fold_id"]
    folds = set(expected[fold_cols].drop_duplicates().itertuples(index=False, name=None))
    expected_hpo = {(reg, fold, m) for reg, fold in folds for m in models}
    hpo_keys = list(hpo[fold_cols + ["model"]].itertuples(index=False, name=None))
    if set(hpo_keys) != expected_hpo or len(hpo_keys) != len(expected_hpo):
        raise ValueError("HPO cache does not match the frozen folds and model set")
    grids = get_hpo_grids()
    for row in hpo.itertuples(index=False):
        if (row.n_features != len(feature_names[model_to_feature_kind(row.model)])
                or not np.isfinite(row.inner_pooled_mse)
                or json.loads(row.selected_config) not in grids[row.model]):
            raise ValueError(f"Invalid HPO row for {row.fold_id}, {row.model}")


def fit_internal_models(
    data: dict[str, Any],
    splits: list[dict[str, Any]],
    expected: pd.DataFrame,
    models: list[str],
    host: np.ndarray,
    guest: np.ndarray,
    max_workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"[Stage 2] Fitting {', '.join(models)} on {len(splits)} frozen outer folds", flush=True)
    lookup = expected.set_index(["fold_id", "row_index"])
    shared = {name: data[name] for name in ("y", "host_index", "guest_index", "ch", "cg", "X_pair")}
    jobs = []
    for sp in splits:
        te = sp["test"]
        jobs.append({
            **shared, "split": sp, "models": models,
            "host_descriptors": host, "guest_descriptors": guest,
            "max_pair_sim_te": lookup.loc[sp["fold_id"], "max_pair_sim"].loc[te].to_numpy(),
            "family_raw_te": data["family"][te],
        })
    outputs = []
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(evaluate_outer_fold_worker, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            outputs.append(future.result())
            n = len(outputs)
            if n % 5 == 0 or n == len(jobs):
                print(f"  Completed {n}/{len(jobs)} folds ({time.perf_counter() - t0:.1f}s)", flush=True)
    pred = pd.concat([r["preds"] for r in outputs], ignore_index=True)
    pred = pred.sort_values(["regime", "fold_index", "model", "seed", "row_index"]).reset_index(drop=True)
    hpo = pd.DataFrame([row for r in outputs for row in r["hpo"]])
    hpo = hpo.sort_values(["regime", "fold_id", "model"]).reset_index(drop=True)
    return pred, hpo


def evaluate_external_regime_worker(job: dict[str, Any]) -> dict[str, Any]:
    label, model = job["tr_label"], job["model"]
    tr, fold_id = job["tr"], job["frozen_fold_id"]
    y, hi, gi = job["y_sb"], job["hi_sb"], job["gi_sb"]
    X_pair, X_external = job["X_pair_sb"], job["X_pair_ext"]

    def matrices(fit: np.ndarray, val: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        X_eval = X_external if val is None else X_pair[val]
        h_ids, g_ids = np.unique(hi[fit]), np.unique(gi[fit])
        if model == "3D_pair_RF":
            g_u, ok_u = job["g3_leg_raw_sb"], job["g3_leg_ok_sb"]
            median = np.median(g_u[g_ids[ok_u[g_ids]]], axis=0).astype(np.float32)
            g_fit = np.where(ok_u[gi[fit], None], g_u[gi[fit]], median)
            g_val, ok_val = (
                (job["g3_leg_raw_ext"], job["g3_leg_ok_ext"]) if val is None
                else (g_u[gi[val]], ok_u[gi[val]])
            )
            g_eval = np.where(ok_val[:, None], g_val, median)
            return np.hstack([X_pair[fit], g_fit]), np.hstack([X_eval, g_eval])

        kind = model_to_feature_kind(model)
        if kind == "proxy":
            h_u, g_u = job["H2_u_sb"], job["G2_u_sb"]
            h_e, g_e = job["H2_ext_raw"], job["G2_ext_raw"]
        else:
            h_u, g_u = job["H3_u_sb"], job["G3_u_sb"]
            h_e, g_e = job["H3_ext_raw"], job["G3_ext_raw"]
        h_fit, g_fit = h_u[hi[fit]], g_u[gi[fit]]
        h_eval, g_eval = (h_e, g_e) if val is None else (h_u[hi[val]], g_u[gi[val]])
        h_train, g_train = h_u[h_ids], g_u[g_ids]
        if kind == "proxy":
            return (
                build_proxy_matrix(X_pair[fit], h_fit, g_fit, h_train, g_train),
                build_proxy_matrix(X_eval, h_eval, g_eval, h_train, g_train),
            )
        return build_fold_locked_matrices(
            X_pair[fit], h_fit, g_fit, h_train, g_train, X_eval, h_eval, g_eval,
        )[kind]

    if fold_id is None:
        inner = build_task_matched_inner_splits("host_cold", tr, job["ch_sb"], job["cg_sb"])
        folds = [(*matrices(f, v), y[f], y[v]) for f, v in inner]
        cfg, inner_mse = select_tree_config(model, folds, get_hpo_grids()[model])
    else:
        cfg, inner_mse = job["hpo_lookup"][(fold_id, model)], np.nan

    X_train, X_eval = matrices(tr, None)
    seed_results = [fit_predict_single(model, cfg, X_train, y[tr], X_eval, s) for s in SEEDS]
    return {
        "tr_label": label,
        "model": model,
        "pred": np.vstack([p for p, _ in seed_results]),
        "importance": np.mean(np.vstack([fi for _, fi in seed_results]), axis=0),
        "selected_config": json.dumps(cfg, sort_keys=True),
        "selected_via": fold_id if fold_id is not None else "train_only_host_cold_cv",
        "inner_pooled_mse": inner_mse,
    }


def write_cache_frame(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    tmp.replace(path)


def load_or_fit_external(
    jobs: list[dict[str, Any]], ext: pd.DataFrame,
    feature_names: dict[str, list[str]], max_workers: int,
) -> dict[str, dict[str, np.ndarray]]:
    pred_path = RESULTS_DIR / "comp3d_external_preds.parquet"
    hpo_path = RESULTS_DIR / "comp3d_external_hpo_configs.csv"
    fi_path = RESULTS_DIR / "comp3d_feature_importance.csv"
    if pred_path.exists() and hpo_path.exists() and fi_path.exists():
        pred_cache = pd.read_parquet(pred_path)
        print(f"[Stage 3] Reusing {len(pred_cache):,} cached external predictions", flush=True)
    else:
        rows, hpo_rows, fi_rows = [], [], []
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            tasks = {pool.submit(evaluate_external_regime_worker, job): job for job in jobs}
            for n, future in enumerate(concurrent.futures.as_completed(tasks), start=1):
                job = tasks[future]
                try:
                    result = future.result()
                except Exception as exc:
                    raise RuntimeError(f"External fit failed for {job['tr_label']}, {job['model']}") from exc
                label, model = result["tr_label"], result["model"]
                print(f"  {n}/{len(jobs)} {label} / {model} ({time.perf_counter() - t0:.1f}s)", flush=True)
                p = result["pred"]
                if p.shape != (len(SEEDS), len(ext)) or not np.isfinite(p).all():
                    raise ValueError(f"Invalid prediction matrix for {label}, {model}")
                rows.append(pd.DataFrame({
                    "train_regime": label, "model": model,
                    "seed": np.repeat(SEEDS, len(ext)), "external_row_index": np.tile(np.arange(len(ext)), len(SEEDS)),
                    "dataset": np.tile(ext["dataset"], len(SEEDS)),
                    "complex_id": np.tile(ext["complex_id"], len(SEEDS)),
                    "y_true": np.tile(ext["log10_Ka_std"], len(SEEDS)), "y_pred": p.reshape(-1),
                }))
                hpo_rows.append({
                    "train_regime": label, "model": model, "selected_via": result["selected_via"],
                    "selected_config": result["selected_config"], "inner_pooled_mse": result["inner_pooled_mse"],
                })
                if label == "full_suprabench_2383":
                    names = (job["pair2d_cols"] + LEGACY_D3_COLS if model == "3D_pair_RF"
                             else feature_names[model_to_feature_kind(model)])
                    for name, value in zip(names, result["importance"], strict=True):
                        fi_rows.append({"scope": label, "model": model, "feature": name, "importance": value})
        pred_cache = pd.concat(rows, ignore_index=True).sort_values(
            ["train_regime", "model", "seed", "external_row_index"]
        )
        write_cache_frame(pred_cache, pred_path)
        write_cache_frame(pd.DataFrame(hpo_rows).sort_values(["train_regime", "model"]), hpo_path)
        write_cache_frame(pd.DataFrame(fi_rows).sort_values(["model", "feature"]), fi_path)

    keys = {(j["tr_label"], j["model"]) for j in jobs}
    groups = pred_cache.groupby(["train_regime", "model"])
    if set(groups.groups) != keys or not np.isfinite(pred_cache["y_pred"]).all():
        raise ValueError("External prediction cache has missing models or nonfinite predictions")
    out: dict[str, dict[str, np.ndarray]] = {}
    for (label, model), p in groups:
        p = p.sort_values(["seed", "external_row_index"])
        for column in ("dataset", "complex_id", "y_true"):
            ref = ext["log10_Ka_std"] if column == "y_true" else ext[column]
            np.testing.assert_array_equal(p[column].to_numpy(), np.tile(ref, len(SEEDS)))
        np.testing.assert_array_equal(p["seed"], np.repeat(SEEDS, len(ext)))
        np.testing.assert_array_equal(p["external_row_index"], np.tile(np.arange(len(ext)), len(SEEDS)))
        out.setdefault(label, {})[model] = p["y_pred"].to_numpy().reshape(len(SEEDS), len(ext))
    return out


def draw_cluster_weights(
    host_codes: np.ndarray, guest_codes: np.ndarray, scheme: str,
    B: int, rng: np.random.Generator,
) -> np.ndarray:
    weights = np.ones((B, len(host_codes)), dtype=np.float64)
    for dimension, codes in (("host_cluster", host_codes), ("guest_cluster", guest_codes)):
        if scheme in (dimension, "owen_crossed"):
            n = int(codes.max() + 1)
            multiplicities = rng.multinomial(n, np.full(n, 1.0 / n), size=B)
            weights *= multiplicities[:, codes]
    return weights


def run_paired_bootstrap(df_can_all: pd.DataFrame, B: int = 3000) -> pd.DataFrame:
    """Paired differences of seed-level R², sharing weights across models, seeds, and DC blocks."""
    baselines = ["PAIR_RF", "3D_pair_RF", "AttentiveFP"]
    models = baselines + ALL_COMP3D_MODELS + NULL_MODELS_TUNED
    contrasts = [(m, "PAIR_RF") for m in baselines[1:] + ALL_COMP3D_MODELS]
    contrasts += [
        (m, ref) for m in ALL_COMP3D_MODELS
        for ref in ["3D_pair_RF", "AttentiveFP", PROXY_MODEL] if m != ref
    ]
    contrasts += [(m, "best_tuned_null") for m in baselines + ALL_COMP3D_MODELS]
    m_indices = [models.index(m) for m, _ in contrasts]
    ref_indices = [models.index(ref) if ref in models else len(models) for _, ref in contrasts]
    null_indices = [models.index(m) for m in NULL_MODELS_TUNED]
    rng = np.random.default_rng(20261205)
    rows = []
    key = ["fold_id", "row_index"]

    def deltas(w: np.ndarray, y: np.ndarray, sqerr: np.ndarray) -> np.ndarray:
        # Center the labels before using weighted moments to avoid cancellation.
        y = y - y.mean()
        weight_sum = w.sum(axis=1)
        sst = w @ (y ** 2) - (w @ y) ** 2 / np.maximum(weight_sum, 1.0)
        weighted_sse = (w @ sqerr).reshape(len(w), len(models), len(SEEDS))
        best = weighted_sse[:, null_indices, :].min(axis=1, keepdims=True)
        with_null = np.concatenate([weighted_sse, best], axis=1)
        sse_delta = (with_null[:, ref_indices, :] - with_null[:, m_indices, :]).mean(axis=2)
        return sse_delta / np.where(sst > 1e-12, sst, np.nan)[:, None]

    for regime in ("host_cold", "guest_cold", "double_cold"):
        sub = df_can_all.loc[df_can_all["regime"].eq(regime) & df_can_all["model"].isin(models)]
        base = sub.loc[sub["model"].eq("PAIR_RF") & sub["seed"].eq(0)].sort_values(key)
        base_index = pd.MultiIndex.from_frame(base[key])
        y_all = base["y_true"].to_numpy(dtype=np.float64)
        sqerr_all = []
        for model in models:
            for seed in SEEDS:
                aligned = sub.loc[sub["model"].eq(model) & sub["seed"].eq(seed)].sort_values(key)
                if (not pd.MultiIndex.from_frame(aligned[key]).equals(base_index)
                        or not np.array_equal(aligned["y_true"], y_all)
                        or not np.isfinite(aligned["y_pred"]).all()):
                    raise ValueError(f"Bootstrap pairing failed for {regime}, {model}, seed {seed}")
                sqerr_all.append((y_all - aligned["y_pred"].to_numpy()) ** 2)
        sqerr_all = np.column_stack(sqerr_all)
        strata = [(regime + "_all", np.ones(len(base), dtype=bool))]
        if regime == "double_cold":
            low = base["max_pair_sim"].to_numpy() < 0.4
            if len(base) != 1716 or low.sum() != 220:
                raise ValueError("Double-cold coverage differs from frozen 1716/220 test appearances")
            strata = [("double_cold_all_1716", strata[0][1]), ("double_cold_low_sim_lt0.4_220", low)]

        for stratum, mask in strata:
            ref = base.loc[mask]
            y, sqerr = y_all[mask], sqerr_all[mask]
            hc, hosts = pd.factorize(ref["canonical_host_sha256"], sort=True)
            gc, guests = pd.factorize(ref["canonical_guest_sha256"], sort=True)
            block_indices = []
            if stratum == "double_cold_all_1716":
                block_indices = [
                    np.flatnonzero(ref["fold_id"].to_numpy() == block)
                    for block in ref["fold_id"].unique()
                ]
            point_weights = np.ones((1, len(y)), dtype=np.float64)
            point = {"pooled": deltas(point_weights, y, sqerr)[0]}
            if block_indices:
                point["equal_block"] = np.mean(
                    [deltas(point_weights[:, idx], y[idx], sqerr[idx])[0] for idx in block_indices],
                    axis=0,
                )
            for scheme in ("host_cluster", "guest_cluster", "owen_crossed"):
                W = draw_cluster_weights(hc, gc, scheme, B, rng)
                boot = {"pooled": deltas(W, y, sqerr)}
                support = {"pooled": np.isfinite(boot["pooled"][:, 0]).astype(int)}
                if block_indices:
                    by_block = np.stack([deltas(W[:, idx], y[idx], sqerr[idx]) for idx in block_indices])
                    # As in the frozen bootstrap, average the defined blocks in each draw.
                    n_defined = np.isfinite(by_block[:, :, 0]).sum(axis=0)
                    boot["equal_block"] = np.nansum(by_block, axis=0) / np.where(
                        n_defined > 0, n_defined, np.nan
                    )[:, None]
                    support["equal_block"] = n_defined
                for unit, matrix in boot.items():
                    valid = support[unit] > 0
                    draws = matrix[valid]
                    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
                    probs = (draws > 0).mean(axis=0)
                    for i, (m, comparator) in enumerate(contrasts):
                        rows.append({
                            "regime": regime, "stratum": stratum, "aggregation": unit,
                            "n_appearances": len(ref), "n_unique_measurements": ref["row_index"].nunique(),
                            "n_canonical_hosts": len(hosts), "n_canonical_guests": len(guests),
                            "bootstrap_scheme": scheme, "model": m, "comparator": comparator,
                            "delta_r2_5seed_mean": point[unit][i],
                            "delta_r2_ci95_lo": lo[i], "delta_r2_ci95_hi": hi[i],
                            "p_delta_gt_0": probs[i],
                            "B_requested": B, "B_valid": int(valid.sum()),
                            "n_blocks_in_point": len(block_indices) if unit == "equal_block" else 1,
                            "min_blocks_in_valid_draw": int(support[unit][valid].min()),
                        })
    return pd.DataFrame(rows)


def measure_macrocycle(mol: Chem.Mol, conf_id: int) -> dict[str, float]:
    pt = Chem.GetPeriodicTable()
    pos = mol.GetConformer(conf_id).GetPositions()
    vdw = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    ring = max(macrocycle_candidates(mol), key=len)
    centered = pos - pos[ring].mean(axis=0)
    _, _, axes = np.linalg.svd(centered[ring], full_matrices=False)
    transverse = centered @ axes[:2].T
    transverse_radii = np.linalg.norm(transverse, axis=1)
    axis_signed_d = 2.0 * float(np.min(transverse_radii - vdw))
    grid = np.arange(-15, 16) / 10.0
    offsets = np.array([(x, y) for x in grid for y in grid if x * x + y * y <= 2.25])
    clearance = np.linalg.norm(transverse[None, :, :] - offsets[:, None, :], axis=2) - vdw
    best_nearby_d = 2.0 * float(clearance.min(axis=1).max())
    return {
        "mol_volume_A3": float(AllChem.ComputeMolVolume(mol, conf_id, gridSpacing=0.2)),
        "ring_mean_pore_A": 2.0 * max(float(np.mean(np.linalg.norm(centered[ring], axis=1) - vdw[ring])), 0.0),
        "axis_free_diameter_A": max(axis_signed_d, 0.0),
        "axis_signed_diameter_A": axis_signed_d,
        "near_axis_max_free_diameter_A": max(best_nearby_d, 0.0),
        "ring_plane_rms_A": float(np.sqrt(np.mean((centered[ring] @ axes[2]) ** 2))),
        "ring_atom_count": len(ring),
    }


def audit_macrocycles(df_led: pd.DataFrame, cond: pd.DataFrame) -> pd.DataFrame:
    tap = "https://raw.githubusercontent.com/slochower/host-guest-benchmarks/06fe6e8ff316e2574f66dd8c849fda29c6868ca2/taproom/systems"
    sampl6 = "https://raw.githubusercontent.com/samplchallenges/SAMPL6/c661d3985af7fa0ba8c64a1774cfb2363cd31bda/host_guest/CB8AndGuests/CB8.sdf"
    sampl7 = "https://raw.githubusercontent.com/samplchallenges/SAMPL7/56c855eb7b95c1aef968285c4f2e9fdc54352182/host_guest/cyclodextrin_derivatives/host_files/bCD.sdf"
    hosts = [
        ("alpha-CD", "\N{GREEK SMALL LETTER ALPHA}-Cyclodextrin", "C36H60O30", 6, [("OpenFF_Taproom", f"{tap}/acd/acd.sdf")]),
        ("beta-CD", "\N{GREEK SMALL LETTER BETA}-Cyclodextrin", "C42H70O35", 7, [("OpenFF_Taproom", f"{tap}/bcd/bcd.sdf"), ("SAMPL7", sampl7)]),
        ("gamma-CD", "\N{GREEK SMALL LETTER GAMMA}-Cyclodextrin", "C48H80O40", 8, []),
        ("CB[6]", "Cucurbit[6]uril", "C36H36N24O12", 6, []),
        ("CB[7]", "Cucurbit[7]uril", "C42H42N28O14", 7, [("OpenFF_Taproom", f"{tap}/cb7/cb7.sdf")]),
        ("CB[8]", "Cucurbit[8]uril", "C48H48N32O16", 8, [("OpenFF_Taproom", f"{tap}/cb8/cb8.sdf"), ("SAMPL6", sampl6)]),
    ]
    by_smi = df_led.set_index("raw_smiles")
    rows = []
    for host, name, formula, n, refs in hosts:
        (smiles,) = cond.loc[cond["host_name"].eq(name), "host_smiles"].unique()
        mol = Chem.MolFromSmiles(smiles)
        if rdMolDescriptors.CalcMolFormula(mol) != formula:
            raise ValueError(f"Unexpected parent host formula for {host}")
        led = by_smi.loc[smiles]
        embedded, cid, status, ff = embed_and_relax_single(mol)
        if cid < 0:
            raise ValueError(f"Could not replay the ledger conformer for {host}")
        geom = measure_macrocycle(embedded, cid)
        replay = (status == led["embed_status"] and ff == led["force_field"]
                  and abs(geom["mol_volume_A3"] - led["vol_3d"]) <= 0.02
                  and abs(geom["ring_mean_pore_A"] - led["pore_diam_3d"]) <= 1e-5)
        common = {
            "host": host, "family": "cyclodextrin" if host.endswith("-CD") else "cucurbituril",
            "repeat_units": n, "formula": formula, "host_smiles": smiles,
        }
        rows.append({
            **common, "source": "SupraBench_ETKDGv3_replay", "source_url": "",
            "status": "ledger_reproduced" if replay else "ledger_replay_differs",
            "embed_status": status, "force_field": ff,
            "ledger_volume_A3": led["vol_3d"], "ledger_ring_mean_pore_A": led["pore_diam_3d"],
            **geom,
        })
        if not refs:
            rows.append({**common, "source": "OpenFF/SAMPL6-9", "source_url": "",
                         "status": "parent_SDF_absent_from_scoped_benchmarks"})
        for source, url in refs:
            record = {**common, "source": source, "source_url": url}
            try:
                with urlopen(url, timeout=10) as response:
                    raw = response.read()
            except (URLError, TimeoutError) as exc:
                rows.append({**record, "status": f"reference_unavailable_{type(exc).__name__}"})
                continue
            ref = next(Chem.ForwardSDMolSupplier(BytesIO(raw), removeHs=False), None)
            if ref is None or not ref.GetNumConformers() or not ref.GetConformer().Is3D():
                rows.append({**record, "status": "invalid_reference_SDF"})
                continue
            ref_graph = Chem.RemoveHs(ref)
            if Chem.MolToSmiles(ref_graph, isomericSmiles=False) != Chem.MolToSmiles(mol, isomericSmiles=False):
                rows.append({**record, "status": "reference_connectivity_mismatch"})
                continue
            exact = Chem.MolToSmiles(ref_graph) == Chem.MolToSmiles(mol)
            ref = Chem.AddHs(ref, addCoords=True)
            rows.append({
                **record, "status": "isomeric_identity_match" if exact else "connectivity_match_stereo_encoding_differs",
                **measure_macrocycle(ref, ref.GetConformer().GetId()),
            })
        print(f"  Macrocycle diagnostic complete for {host}", flush=True)
    return pd.DataFrame(rows)


def add_baseline_deltas(summary: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    out = summary.copy()
    for model, col in [("PAIR_RF", "delta_r2_vs_pair_rf"), (PROXY_MODEL, "delta_r2_vs_2d_proxy")]:
        ref = summary.loc[summary["model"] == model, group_by + ["r2_mean"]].rename(
            columns={"r2_mean": "_reference_r2"}
        )
        out = out.merge(ref, on=group_by, how="left", validate="many_to_one")
        out[col] = out["r2_mean"] - out.pop("_reference_r2")
    return out


def write_report(
    df_led: pd.DataFrame,
    df_internal: pd.DataFrame,
    df_lowsim: pd.DataFrame,
    df_external: pd.DataFrame,
    df_boot: pd.DataFrame,
    df_fi: pd.DataFrame,
    df_macro: pd.DataFrame,
) -> Path:
    report_path = RESULTS_DIR / "COMPLEMENTARITY_3D_SUMMARY.md"
    models = ["PAIR_RF", "3D_pair_RF", PROXY_MODEL] + COMP3D_MODELS + [
        "AttentiveFP", "XGB_pair", "LGBM_pair", "GINE",
    ]
    internal = df_internal.set_index(["regime", "unit", "model"])
    low = df_lowsim.set_index(["scope", "group", "model"])
    external = df_external.set_index(["train_regime", "external_cohort", "model"])
    owen = df_boot.loc[df_boot["bootstrap_scheme"].eq("owen_crossed")].set_index(
        ["stratum", "aggregation", "model", "comparator"],
    )
    if not all(frame.index.is_unique for frame in (internal, low, external, owen)):
        raise ValueError("Duplicate metric keys in the report inputs")
    embedded = df_macro.loc[df_macro["source"].eq("SupraBench_ETKDGv3_replay")]

    lines: list[str] = ["# 3D Complementarity Analysis | 3D host–guest complementarity", ""]

    def table(headers: list[str], rows) -> None:
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
        lines.append("")

    def fmt(v: Any, decimals: int = 4, signed: bool = False) -> str:
        return f"{v:{'+' if signed else ''}.{decimals}f}" if pd.notna(v) else "—"

    def interval(r: pd.Series) -> str:
        return f"[{r['delta_r2_ci95_lo']:+.4f}, {r['delta_r2_ci95_hi']:+.4f}]"

    lines.extend([
        "## Protocol and recovery", "",
        "The legacy artifacts reach internal predictions and HPO for 35 folds. Their file sequence "
        "places the interruption before the external summary. The prior exit reason is unknown. "
        "The earlier external stage exposed no progress per model and checkpointed after all regimes. "
        "The revised runner validates existing predictions against frozen fold keys, labels and similarities "
        "and saves the external predictions and selected settings separately.", "",
        f"The 3D ledger covers {len(df_led):,} molecules with {df_led['embed_status'].ne('failed').sum():,} "
        f"successful embeddings and {df_led['gasteiger_ok'].sum():,} finite Gasteiger charge sets. "
        "Geometry uses one deterministic ETKDGv3 conformer per active molecule with vacuum MMFF94s "
        "or UFF relaxation where parameters are available. Fold-local imputation uses unique training entities.", "",
        "The coordinate-free RF adds 31 columns to the frozen 32D pair input. These cover Labute ASA "
        "and MolMR with guest-to-host ratios, minimum-cycle-basis macrocycle size, topological flexibility "
        "and Gasteiger/PEOE-VSA charge and polarity interactions. The 2D and 3D RFs use the same "
        "12-candidate grid, 4 task-matched inner folds and 5 outer refit seeds. Reported R² values are "
        "means of the five seed-level scores. Pairwise ΔR² compares the fitted feature sets directly. "
        "The FullComp and proxy feature sets overlap and have different additional columns, so their "
        "difference estimates a representation contrast.", "",
        "PAIR_RF and AttentiveFP use frozen revision predictions internally and frozen revision metrics "
        "externally. The external guest-only 3D baseline is fitted here with its legacy guest descriptor "
        "recipe. External models train on SupraBench with the named full or family-excluded regime.", "",
        "## Canonical folds", "",
    ])
    canonical = [
        ("row_random", "pooled"), ("host_cold", "pooled"), ("guest_cold", "pooled"),
        ("double_cold", "pooled"), ("double_cold", "equal_block"),
    ]
    table(
        ["Regime", "Unit", "Model", "Appearances", "R²", "Δ vs PAIR_RF", "Δ vs 2D proxy",
         "Δ vs tuned null", "MAE", "Spearman"],
        ((reg, unit, m, int(r["n_appearances"]), fmt(r["r2_mean"]),
          fmt(r["delta_r2_vs_pair_rf"], signed=True), fmt(r["delta_r2_vs_2d_proxy"], signed=True),
          fmt(r["margin_std_mean"], signed=True), fmt(r["mae_mean"]), fmt(r["spearman_mean"]))
         for reg, unit in canonical for m in models for r in [internal.loc[(reg, unit, m)]]),
    )

    lines.extend(["## Double-cold similarity strata", ""])
    table(
        ["Similarity", "Model", "Appearances", "R²", "Δ vs PAIR_RF", "Δ vs 2D proxy", "MAE"],
        ((b, m, int(r["n_appearances"]), fmt(r["r2_mean"]), fmt(r["delta_r2_vs_pair_rf"], signed=True),
          fmt(r["delta_r2_vs_2d_proxy"], signed=True), fmt(r["mae_mean"]))
         for b in ("<0.4", "0.4-0.6", ">=0.6") for m in models
         for r in [low.loc[("sim_stratum", b, m)]]),
    )

    lines.extend([
        "## Paired 95% uncertainty", "",
        "Each of 3,000 crossed bootstrap draws resamples canonical hosts and guests independently. "
        "The product of the two entity multiplicities weights every appearance of a pair. Each draw "
        "shares weights across models and seeds. Equal-block ΔR² averages the defined block differences "
        "using the same weights. The CSV gives all crossed, host-only and guest-only CIs, plus contrasts "
        "with the guest-only baseline, AttentiveFP and the best tuned null reselected in each draw. "
        "These intervals quantify uncertainty on the evaluated predictions. "
        "[Owen's pigeonhole bootstrap](https://doi.org/10.1214/07-AOAS122)", "",
    ])
    table(
        ["Stratum", "Unit", "Model", "Comparator", "ΔR²", "Owen 95% CI", "Valid draws"],
        ((stratum, unit, model, comparator, fmt(r["delta_r2_5seed_mean"], signed=True),
          interval(r), int(r["B_valid"]))
         for (stratum, unit, model, comparator), r in owen.iterrows()
         if comparator == "PAIR_RF" or (comparator == PROXY_MODEL and model in COMP3D_MODELS)),
    )

    lines.extend(["## Major host-family holdouts", ""])
    table(
        ["Family", "Model", "Measurements", "R²", "Δ vs PAIR_RF", "Δ vs 2D proxy", "MAE", "Spearman",
         "Mean obs − pred"],
        ((family, m, int(r["n_appearances"]), fmt(r["r2_mean"]), fmt(r["delta_r2_vs_pair_rf"], signed=True),
          fmt(r["delta_r2_vs_2d_proxy"], signed=True), fmt(r["mae_mean"]), fmt(r["spearman_mean"]),
          fmt(r["offset_mean"], signed=True))
         for family in ("cyclodextrin", "cucurbituril", "calixarene", "miscellaneous_hosts")
         for m in models for r in [internal.loc[("family_cold", family, m)]]),
    )

    lines.extend(["## External OpenFF / SAMPL6–9 ITC zero-shot", ""])
    focus = [
        ("full_suprabench_2383", "ext_itc_pair_disjoint_all_81"),
        ("full_suprabench_2383", "ext_itc_guest_and_pair_disjoint_44"),
        ("full_suprabench_2383", "ext_itc_SAMPL7_9_unseen_modified_CDs_21"),
        ("full_suprabench_2383", "ext_itc_SAMPL7_TrimerTrip_clip_16"),
        ("suprabench_no_cyclodextrin_2031", "ext_ood_cyclodextrin_all_itc_71"),
        ("suprabench_no_cucurbituril_1650", "ext_ood_cucurbituril_all_itc_48"),
    ]
    table(
        ["Train regime", "Cohort", "n", "Model", "R²", "Δ vs PAIR_RF", "Δ vs 2D proxy",
         "MAE", "Spearman", "Mean obs − pred"],
        ((tr, cohort, int(r["n_complexes"]), m, fmt(r["r2_mean"]), fmt(r["delta_r2_vs_pair_rf"], signed=True),
          fmt(r["delta_r2_vs_2d_proxy"], signed=True), fmt(r["mae_mean"]), fmt(r["spearman_mean"]),
          fmt(r["signed_offset_mean"], signed=True))
         for tr, cohort in focus for m in [m for m in models if m not in ("XGB_pair", "LGBM_pair")]
         for r in [external.loc[(tr, cohort, m)]]),
    )

    lines.extend([
        "## Conformer fidelity", "",
        "The voxelized volume is occupied molecular volume. The model's pore feature uses twice the "
        "mean ring-atom clearance from the ring centroid. The straight-axis clearance uses the "
        "smallest van der Waals clearance along the least-variance axis through that centroid, "
        "including hydrogens. The nearby-column check uses the widest parallel straight channel "
        "found on a 0.1 Å grid within 1.5 Å of the axis. Both characterize straight access for this "
        "coordinate snapshot. "
        "The benchmark SDFs provide deposited starting coordinates. "
        "[OpenFF Taproom](https://github.com/slochower/host-guest-benchmarks/tree/06fe6e8ff316e2574f66dd8c849fda29c6868ca2) "
        "[SAMPL6 starting files](https://github.com/samplchallenges/SAMPL6/blob/c661d3985af7fa0ba8c64a1774cfb2363cd31bda/host_guest_description.md) "
        "[SAMPL7 starting files](https://github.com/samplchallenges/SAMPL7/blob/56c855eb7b95c1aef968285c4f2e9fdc54352182/host_guest_description.md)", "",
    ])
    table(
        ["Host", "Source", "Identity / replay", "Volume (Å³)", "Ring-mean pore (Å)",
         "Straight-axis clearance (Å)", "Best nearby clearance (Å)"],
        ((r.host, r.source, r.status, fmt(r.mol_volume_A3, 2), fmt(r.ring_mean_pore_A, 2),
          fmt(r.axis_free_diameter_A, 2), fmt(r.near_axis_max_free_diameter_A, 2))
         for r in df_macro.itertuples(index=False)),
    )
    for family, group in embedded.groupby("family", sort=False):
        group = group.sort_values("repeat_units")
        vol_ok = (np.diff(group["ledger_volume_A3"]) > 0).all()
        pore_ok = (np.diff(group["ledger_ring_mean_pore_A"]) > 0).all()
        axis_ok = (np.diff(group["axis_free_diameter_A"]) > 0).all()
        lines.append(
            f"- {family} increasing with ring size. Occupied volume **{vol_ok}**, ring-mean "
            f"pore **{pore_ok}**, straight-axis clearance **{axis_ok}**."
        )
    blocked = int(embedded["axis_free_diameter_A"].eq(0).sum())
    nearby_blocked = int(embedded["near_axis_max_free_diameter_A"].eq(0).sum())
    refs = df_macro.loc[df_macro["status"].isin(["isomeric_identity_match", "connectivity_match_stereo_encoding_differs"])]
    n_open_refs = int(refs["axis_free_diameter_A"].gt(0).sum())
    lines.extend([
        "",
        f"Centerline access is occluded in {blocked}/{len(embedded)} vacuum snapshots. "
        f"The nearby-axis search leaves {nearby_blocked}/{len(embedded)} occluded. "
        f"{n_open_refs}/{len(refs)} benchmark SDF entries have positive centerline clearance. "
        "CB[7] and CB[8] matches establish connectivity. Their stereochemical encodings differ "
        "between the benchmark and SupraBench source.", "",
        "Published native CD internal diameters are 4.7–5.3, 6.0–6.5, and 7.5–8.3 Å. "
        "Published CB[6/7/8] portal diameters are 3.9, 5.4, and 6.9 Å. "
        "These quantities use physical cavity or rim definitions and provide independent ordering checks. "
        "[Cyclodextrin Table I](https://pmc.ncbi.nlm.nih.gov/articles/PMC3225529/) "
        "[Cucurbituril Table 1](https://pubs.rsc.org/en/content/articlehtml/2024/md/d3md00596h)", "",
        "## Manuscript and SI recommendation", "",
    ])
    full = "3D_FullComp_RF"
    for stratum, unit in [("double_cold_all_1716", "pooled"), ("double_cold_all_1716", "equal_block"),
                          ("double_cold_low_sim_lt0.4_220", "pooled")]:
        b = owen.loc[(stratum, unit, full, PROXY_MODEL)]
        lines.append(
            f"- {stratum}, {unit}. FullComp RF vs 2D proxy {b['delta_r2_5seed_mean']:+.4f} "
            f"with Owen 95% CI {interval(b)}."
        )
    vs_proxy = owen.loc[("double_cold_all_1716", "pooled", full, PROXY_MODEL)]
    low_vs_proxy = owen.loc[("double_cold_low_sim_lt0.4_220", "pooled", full, PROXY_MODEL)]
    low_proxy_gain = owen.loc[("double_cold_low_sim_lt0.4_220", "pooled", PROXY_MODEL, "PAIR_RF")]
    n_ext_up = sum(external.loc[(tr, coh, full), "delta_r2_vs_2d_proxy"] > 0 for tr, coh in focus)
    lines.extend([
        "",
        f"FullComp RF exceeded the proxy on {n_ext_up}/{len(focus)} external cohort comparisons. "
        "The cohorts have overlapping membership.", "",
    ])
    if min(vs_proxy["delta_r2_ci95_lo"], low_vs_proxy["delta_r2_ci95_lo"]) > 0:
        lines.append("Use the geometry-vs-proxy result in the main text for the evaluated double-cold settings with positive intervals.")
    else:
        lines.append(
            "Use a compact main-text comparison of PAIR_RF, the 2D proxy and FullComp RF if discussing "
            f"the source of extrapolation gains. The 2D proxy vs PAIR_RF at s < 0.4 is "
            f"{low_proxy_gain['delta_r2_5seed_mean']:+.4f} with Owen 95% CI {interval(low_proxy_gain)}. "
            f"That stratum contains {int(low_proxy_gain['n_appearances'])} test appearances from "
            f"{int(low_proxy_gain['n_unique_measurements'])} unique measurements. Report the geometry–proxy "
            "contrast alongside it. The single-conformer geometry belongs in the SI as a representation diagnostic."
        )
    lines.extend([
        "Place the full model, family and external matrices, one-axis conformer diagnostic, and secondary "
        "bootstrap schemes in the SI. Use physical language at the feature level. The macrocycle inputs "
        "are single free-host conformers, and SDF agreement is a coordinate check.", "",
        "## Supplementary feature importances", "",
        "These importances describe the full SupraBench refits used for external prediction. "
        "The internal prediction checkpoints contain predictions and settings. They carry no fitted "
        "tree importances.", "",
    ])
    top = (df_fi.sort_values(["model", "importance"], ascending=[True, False])
           .groupby("model", sort=False).head(10))
    table(["Model", "Feature", "Importance"],
          ((r.model, f"`{r.feature}`", fmt(r.importance)) for r in top.itertuples(index=False)))
    tmp = RESULTS_DIR / "comp3d_report.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(report_path)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--internal-cache-only", action="store_true",
                        help="Validate and finish internal prediction caches, then exit.")
    args = parser.parse_args()
    max_workers = max(1, min(args.max_workers, 10))
    t_start = time.perf_counter()

    # Collect all unique SMILES across SupraBench + external OpenFF/SAMPL6-9
    tab_probe = np.load(
        SCRUB_ROOT / "data/canonical_cpu/features/tabular_features.npz", allow_pickle=True
    )
    ext_all = pd.read_csv(EXT_CSV)
    ext = ext_all[~ext_all["is_repackaged_sampl6_9"].astype(bool)].copy().reset_index(drop=True)
    all_smiles = (
        [str(s) for s in tab_probe["unique_host_smiles"]]
        + [str(s) for s in tab_probe["unique_guest_smiles"]]
        + ext["host_smiles"].astype(str).tolist()
        + ext["guest_smiles"].astype(str).tolist()
    )

    df_led = build_or_load_mol3d_ledger(all_smiles, max_workers=max_workers)
    data, splits = load_suprabench_and_splits(df_led)

    # Load frozen revised baseline predictions strictly read-only
    df_rev_can = pd.read_parquet(REV_RESULTS / "predictions_revised_canonical.parquet")
    df_rev_fam = pd.read_parquet(REV_RESULTS / "predictions_revised_family.parquet")
    df_rev_hpo = pd.read_csv(REV_RESULTS / "hpo_selected_configs.csv")

    sim_can = (
        df_rev_can[(df_rev_can["model"] == "sim_knn_k5") & (df_rev_can["seed"] == 0)][
            ["fold_id", "row_index", "max_pair_sim"]
        ]
        .set_index(["fold_id", "row_index"])["max_pair_sim"]
    )
    sim_fam = (
        df_rev_fam[(df_rev_fam["model"] == "sim_knn_k5") & (df_rev_fam["seed"] == 0)][
            ["fold_id", "row_index", "max_pair_sim"]
        ]
        .set_index(["fold_id", "row_index"])["max_pair_sim"]
    )

    # Stage 2: Validate frozen 3D fold artifacts, then add the coordinate-free control.
    feat_names_map = get_feature_names_by_kind(data["pair2d_cols"])
    expected = expected_prediction_rows(data, splits, pd.concat([sim_can, sim_fam]))
    can_path = RESULTS_DIR / "comp3d_canonical_preds.parquet"
    fam_path = RESULTS_DIR / "comp3d_family_preds.parquet"
    hpo_path = RESULTS_DIR / "comp3d_hpo_configs.csv"
    present = [p.exists() for p in (can_path, fam_path, hpo_path)]
    if any(present) and not all(present):
        raise ValueError("Incomplete 3D prediction/HPO cache")
    if all(present):
        df_proto_can = pd.read_parquet(can_path)
        df_proto_fam = pd.read_parquet(fam_path)
        if df_proto_can["regime"].eq("family_cold").any() or not df_proto_fam["regime"].eq("family_cold").all():
            raise ValueError("Canonical and family prediction caches are mispartitioned")
        df_comp3d_hpo = pd.read_csv(hpo_path)
        validate_prediction_cache(
            pd.concat([df_proto_can, df_proto_fam], ignore_index=True), df_comp3d_hpo,
            COMP3D_MODELS, expected, feat_names_map,
        )
        print(f"[Stage 2] Validated and reused {len(df_proto_can):,} canonical / "
              f"{len(df_proto_fam):,} family predictions and {len(df_comp3d_hpo)} 3D HPO selections",
              flush=True)
    else:
        pred3, df_comp3d_hpo = fit_internal_models(
            data, splits, expected, COMP3D_MODELS, data["H3_unique"], data["G3_unique"], max_workers,
        )
        validate_prediction_cache(pred3, df_comp3d_hpo, COMP3D_MODELS, expected, feat_names_map)
        family = pred3["regime"].eq("family_cold")
        df_proto_can, df_proto_fam = pred3[~family], pred3[family]
        write_cache_frame(df_proto_can, can_path)
        write_cache_frame(df_proto_fam, fam_path)
        write_cache_frame(df_comp3d_hpo, hpo_path)

    proxy = build_2d_proxy_descriptors(df_led)
    data["H2_proxy_unique"] = proxy.loc[data["unique_host_smiles"]].to_numpy(dtype=np.float32)
    data["G2_proxy_unique"] = proxy.loc[data["unique_guest_smiles"]].to_numpy(dtype=np.float32)
    proxy_path = RESULTS_DIR / "proxy2d_preds.parquet"
    proxy_hpo_path = RESULTS_DIR / "proxy2d_hpo_configs.csv"
    if proxy_path.exists() and proxy_hpo_path.exists():
        df_proxy = pd.read_parquet(proxy_path)
        df_proxy_hpo = pd.read_csv(proxy_hpo_path)
        validate_prediction_cache(df_proxy, df_proxy_hpo, [PROXY_MODEL], expected, feat_names_map)
        print(f"[Stage 2] Validated and reused {len(df_proxy):,} proxy predictions", flush=True)
    else:
        df_proxy, df_proxy_hpo = fit_internal_models(
            data, splits, expected, [PROXY_MODEL], data["H2_proxy_unique"],
            data["G2_proxy_unique"], max_workers,
        )
        validate_prediction_cache(df_proxy, df_proxy_hpo, [PROXY_MODEL], expected, feat_names_map)
        write_cache_frame(df_proxy, proxy_path)
        write_cache_frame(df_proxy_hpo, proxy_hpo_path)
    if args.internal_cache_only:
        print("[DONE] Internal prediction caches validated and complete", flush=True)
        return

    family = df_proxy["regime"].eq("family_cold")
    df_proto_can = pd.concat([df_proto_can, df_proxy[~family]], ignore_index=True)
    df_proto_fam = pd.concat([df_proto_fam, df_proxy[family]], ignore_index=True)
    df_comp3d_hpo = pd.concat([df_comp3d_hpo, df_proxy_hpo], ignore_index=True)

    # Stage 3: External OpenFF / SAMPL6-9 ITC zero-shot evaluation
    print("[Stage 3] Evaluating external OpenFF/SAMPL6-9 ITC cohorts...", flush=True)
    t_s3 = time.perf_counter()
    led_idx = df_led.set_index("raw_smiles")
    ext_h_smi = ext["host_smiles"].astype(str).tolist()
    ext_g_smi = ext["guest_smiles"].astype(str).tolist()
    X_pair_ext = build_2d_pair_features_from_smiles(ext_h_smi, ext_g_smi)
    H3_ext_raw = led_idx.loc[ext_h_smi, MOL3D_COLS].to_numpy(dtype=np.float32)
    G3_ext_raw = led_idx.loc[ext_g_smi, MOL3D_COLS].to_numpy(dtype=np.float32)
    H2_ext_raw = proxy.loc[ext_h_smi].to_numpy(dtype=np.float32)
    G2_ext_raw = proxy.loc[ext_g_smi].to_numpy(dtype=np.float32)
    g3_leg_ok_ext = led_idx.loc[ext_g_smi, "legacy_g3_ok"].to_numpy(dtype=bool)
    g3_leg_raw_ext = led_idx.loc[
        ext_g_smi, ["legacy_" + c for c in LEGACY_D3_COLS]
    ].to_numpy(dtype=np.float32)

    hpo_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, r in df_comp3d_hpo.iterrows():
        hpo_lookup[(str(r["fold_id"]), str(r["model"]))] = json.loads(str(r["selected_config"]))
    for _, r in df_rev_hpo[df_rev_hpo["model"] == "3D_pair_RF"].iterrows():
        hpo_lookup[(str(r["fold_id"]), "3D_pair_RF")] = json.loads(str(r["selected_config"]))

    ext_regimes = [
        ("full_suprabench_2383", np.arange(len(data["y"]), dtype=np.int64), None),
        (
            "suprabench_no_cyclodextrin_2031",
            np.where(data["family"] != "cyclodextrin")[0].astype(np.int64),
            "family_cold/cyclodextrin",
        ),
        (
            "suprabench_no_cucurbituril_1650",
            np.where(data["family"] != "cucurbituril")[0].astype(np.int64),
            "family_cold/cucurbituril",
        ),
        (
            "suprabench_no_cavitand_2304",
            np.where(data["family"] != "cavitand")[0].astype(np.int64),
            "family_cold/cavitand",
        ),
    ]
    ext_jobs = [
        {
            "tr_label": lbl,
            "model": model,
            "tr": tr_idx,
            "frozen_fold_id": ffid,
            "hpo_lookup": hpo_lookup,
            "y_sb": data["y"],
            "hi_sb": data["host_index"],
            "gi_sb": data["guest_index"],
            "ch_sb": data["ch"],
            "cg_sb": data["cg"],
            "X_pair_sb": data["X_pair"],
            "H3_u_sb": data["H3_unique"],
            "G3_u_sb": data["G3_unique"],
            "H2_u_sb": data["H2_proxy_unique"],
            "G2_u_sb": data["G2_proxy_unique"],
            "g3_leg_ok_sb": data["g3_legacy_ok"],
            "g3_leg_raw_sb": data["g3_legacy_raw"],
            "X_pair_ext": X_pair_ext,
            "H3_ext_raw": H3_ext_raw,
            "G3_ext_raw": G3_ext_raw,
            "H2_ext_raw": H2_ext_raw,
            "G2_ext_raw": G2_ext_raw,
            "g3_leg_ok_ext": g3_leg_ok_ext,
            "g3_leg_raw_ext": g3_leg_raw_ext,
            "pair2d_cols": data["pair2d_cols"],
        }
        for lbl, tr_idx, ffid in ext_regimes
        for model in ALL_COMP3D_MODELS + ["3D_pair_RF"]
    ]

    ext_preds_by_regime = load_or_fit_external(ext_jobs, ext, feat_names_map, max_workers)
    df_fi = pd.read_csv(RESULTS_DIR / "comp3d_feature_importance.csv")

    # Assemble External Summary side-by-side with frozen external_zeroshot_benchmark.csv
    df_ext_frozen = pd.read_csv(REV_RESULTS / "external_zeroshot_benchmark.csv")
    itc_mask = ext["assay_technique"].values == "ITC"
    lp_pair = ext["strictly_pair_disjoint_leakproof"].astype(bool).values
    lp_gp = ext["strictly_guest_and_pair_disjoint_leakproof"].astype(bool).values
    lp_host = ext["strictly_host_disjoint_leakproof"].astype(bool).values
    y_ext = ext["log10_Ka_std"].to_numpy(dtype=np.float64)

    cohorts = [
        ("full_suprabench_2383", "ext_itc_pair_disjoint_all_81", itc_mask & lp_pair),
        ("full_suprabench_2383", "ext_itc_guest_and_pair_disjoint_44", itc_mask & lp_gp),
        ("full_suprabench_2383", "ext_itc_host_disjoint_all_37", itc_mask & lp_host),
        (
            "full_suprabench_2383",
            "ext_itc_SAMPL7_9_unseen_modified_CDs_21",
            itc_mask & lp_host & (ext["host_family"].values == "cyclodextrin"),
        ),
        (
            "full_suprabench_2383",
            "ext_itc_SAMPL7_TrimerTrip_clip_16",
            itc_mask & (ext["host_code"].values == "clip"),
        ),
        (
            "full_suprabench_2383",
            "ext_itc_SAMPL9_WP6_pair_disjoint_10",
            itc_mask & lp_pair & (ext["host_family"].values == "pillararene"),
        ),
        (
            "suprabench_no_cyclodextrin_2031",
            "ext_ood_cyclodextrin_all_itc_71",
            itc_mask & (ext["host_family"].values == "cyclodextrin"),
        ),
        (
            "suprabench_no_cyclodextrin_2031",
            "ext_ood_cyclodextrin_guest_disjoint_itc",
            itc_mask
            & (ext["host_family"].values == "cyclodextrin")
            & (~ext["sb_overlap_nostereo_op_guest"].astype(bool).values),
        ),
        (
            "suprabench_no_cucurbituril_1650",
            "ext_ood_cucurbituril_all_itc_48",
            itc_mask & (ext["host_family"].values == "cucurbituril"),
        ),
        (
            "suprabench_no_cavitand_2304",
            "ext_ood_cavitand_all_itc_46",
            itc_mask & (ext["host_family"].values == "cavitand"),
        ),
        (
            "full_suprabench_2383",
            "ext_itc_all_178_diagnostic",
            itc_mask,
        ),
    ]

    ext_new_rows = []
    ym_full = float(np.mean(data["y"]))
    for tr_lbl, coh_name, cmask in cohorts:
        idx = np.where(cmask)[0]
        yt = y_ext[idx]
        f_sub = df_ext_frozen[
            (df_ext_frozen["train_regime"] == tr_lbl)
            & (df_ext_frozen["external_cohort"] == coh_name)
        ]
        if len(f_sub) > 0:
            if set(f_sub["n_complexes"]) != {len(idx)}:
                raise ValueError(f"External cohort does not match the frozen count: {coh_name}")
            bn_name = str(f_sub["best_null_name"].iloc[0])
            bn_r2_mean = float(f_sub["best_null_r2_mean"].iloc[0])
        else:
            if coh_name != "ext_itc_all_178_diagnostic" or len(idx) != 178:
                raise ValueError(f"Missing frozen cohort: {coh_name}")
            bn_name = "train_mean_const"
            bn_r2_mean = std_r2(yt, np.full(len(yt), ym_full))

        pmap = ext_preds_by_regime[tr_lbl]
        for mname in ["3D_pair_RF"] + ALL_COMP3D_MODELS:
            parr = pmap[mname]
            r2s = [std_r2(yt, parr[s, idx]) for s in range(len(SEEDS))]
            maes = [float(mean_absolute_error(yt, parr[s, idx])) for s in range(len(SEEDS))]
            rhos = [safe_spearman(yt, parr[s, idx]) for s in range(len(SEEDS))]
            offs = [float(np.mean(yt - parr[s, idx])) for s in range(len(SEEDS))]
            ext_new_rows.append(
                {
                    "train_regime": tr_lbl,
                    "external_cohort": coh_name,
                    "n_complexes": int(len(idx)),
                    "model": mname,
                    "r2_mean": float(np.mean(r2s)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                    "spearman_mean": float(np.nanmean(rhos)),
                    "signed_offset_mean": float(np.mean(offs)),
                    "margin_vs_best_null_mean": float(np.mean(r2s) - bn_r2_mean),
                    "best_null_name": bn_name,
                    "best_null_r2_mean": bn_r2_mean,
                }
            )

    df_external_all = add_baseline_deltas(
        pd.concat([df_ext_frozen, pd.DataFrame(ext_new_rows)], ignore_index=True),
        ["train_regime", "external_cohort"],
    )
    write_cache_frame(df_external_all, RESULTS_DIR / "comp3d_external_summary.csv")
    print(f"[Stage 3] External summary saved in {time.perf_counter() - t_s3:.1f}s.", flush=True)

    # Stage 4: Internal Summary + Low-Sim Strata + Paired Bootstrap CIs + Report
    print("[Stage 4] Aggregating internal summaries, low-sim strata & paired bootstrap CIs...", flush=True)
    df_can_combined = pd.concat([df_rev_can, df_proto_can], ignore_index=True)
    df_fam_combined = pd.concat([df_rev_fam, df_proto_fam], ignore_index=True)

    df_rev_summary = pd.read_csv(REV_RESULTS / "revised_metrics_summary.csv")
    proto_summary_rows = []

    for regime in ["row_random", "host_cold", "guest_cold", "double_cold"]:
        sub_r = df_can_combined[df_can_combined["regime"] == regime]
        null_by_seed = {}
        null_grd_by_seed = {}
        best_null_name_s0 = ""
        for s in SEEDS:
            ss_null = sub_r[(sub_r["seed"] == s) & (sub_r["model"].isin(NULL_MODELS_TUNED))]
            n_scores = {
                nu: std_r2(
                    ss_null[ss_null["model"] == nu]["y_true"].values,
                    ss_null[ss_null["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            ng_scores = {
                nu: grd_r2(
                    ss_null[ss_null["model"] == nu]["y_true"].values,
                    ss_null[ss_null["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            bn = max(NULL_MODELS_TUNED, key=lambda k: n_scores[k])
            if s == 0:
                best_null_name_s0 = bn
            null_by_seed[s] = n_scores[bn]
            fg = [v for v in ng_scores.values() if np.isfinite(v)]
            null_grd_by_seed[s] = max(fg) if fg else np.nan

        for m in ALL_COMP3D_MODELS:
            sm = sub_r[sub_r["model"] == m]
            r2s, maes, rhos, m_stds, m_grds = [], [], [], [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                yt, yp = sms["y_true"].values, sms["y_pred"].values
                rv = std_r2(yt, yp)
                r2s.append(rv)
                maes.append(float(mean_absolute_error(yt, yp)))
                rhos.append(safe_spearman(yt, yp))
                m_stds.append(rv - null_by_seed[s])
                m_grds.append(rv - null_grd_by_seed[s])
            proto_summary_rows.append(
                {
                    "regime": regime,
                    "unit": "pooled",
                    "model": m,
                    "n_appearances": int(len(sm[sm["seed"] == 0])),
                    "r2_mean": float(np.mean(r2s)),
                    "r2_sd": float(np.std(r2s, ddof=1)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                    "spearman_mean": float(np.mean(rhos)),
                    "margin_std_mean": float(np.mean(m_stds)),
                    "margin_std_sd": float(np.std(m_stds, ddof=1)),
                    "margin_std_min": float(np.min(m_stds)),
                    "margin_std_max": float(np.max(m_stds)),
                    "margin_grd_mean": float(np.mean(m_grds)),
                    "best_null_seed0": best_null_name_s0,
                    "best_null_r2_mean": float(np.mean(list(null_by_seed.values()))),
                    "offset_mean": np.nan,
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                }
            )

        if regime == "double_cold":
            blocks = sorted(sub_r["fold_id"].unique())
            blk_rows = []
            for s in SEEDS:
                ss = sub_r[sub_r["seed"] == s]
                for bid in blocks:
                    sb = ss[ss["fold_id"] == bid]
                    n_b = int(len(sb[sb["model"] == COMP3D_MODELS[0]]))
                    bn_std = max(
                        std_r2(
                            sb[sb["model"] == nu]["y_true"].values,
                            sb[sb["model"] == nu]["y_pred"].values,
                        )
                        for nu in NULL_MODELS_TUNED
                    )
                    fg = [
                        grd_r2(
                            sb[sb["model"] == nu]["y_true"].values,
                            sb[sb["model"] == nu]["y_pred"].values,
                        )
                        for nu in NULL_MODELS_TUNED
                    ]
                    fg = [v for v in fg if np.isfinite(v)]
                    bn_grd = max(fg) if fg else np.nan
                    for m in ALL_COMP3D_MODELS:
                        sm = sb[sb["model"] == m]
                        yt, yp = sm["y_true"].values, sm["y_pred"].values
                        rv = std_r2(yt, yp)
                        blk_rows.append(
                            {
                                "seed": s,
                                "fold_id": bid,
                                "n_b": n_b,
                                "model": m,
                                "r2_std": rv,
                                "mae": float(mean_absolute_error(yt, yp)),
                                "spearman": safe_spearman(yt, yp),
                                "margin_std": rv - bn_std,
                                "margin_grd": rv - bn_grd,
                                "best_null_r2": bn_std,
                            }
                        )
            bsdf = pd.DataFrame(blk_rows)
            for agg_unit in ["equal_block", "appearance_weighted"]:
                for m in ALL_COMP3D_MODELS:
                    sm = bsdf[bsdf["model"] == m]
                    s_r2, s_mae, s_rho, s_ms, s_mg, s_bn, s_pos = [], [], [], [], [], [], []
                    for s in SEEDS:
                        sms = sm[sm["seed"] == s]
                        w = (
                            np.ones(len(sms))
                            if agg_unit == "equal_block"
                            else sms["n_b"].to_numpy(dtype=np.float64)
                        )
                        s_r2.append(float(np.average(sms["r2_std"], weights=w)))
                        s_mae.append(float(np.average(sms["mae"], weights=w)))
                        s_rho.append(float(np.nanmean(sms["spearman"])))
                        s_ms.append(float(np.average(sms["margin_std"], weights=w)))
                        s_mg.append(float(np.average(sms["margin_grd"], weights=w)))
                        s_bn.append(float(np.average(sms["best_null_r2"], weights=w)))
                        s_pos.append(int((sms["margin_std"] > 0).sum()))
                    proto_summary_rows.append(
                        {
                            "regime": "double_cold",
                            "unit": agg_unit,
                            "model": m,
                            "n_appearances": int(sm.loc[sm["seed"].eq(0), "n_b"].sum()),
                            "r2_mean": float(np.mean(s_r2)),
                            "r2_sd": float(np.std(s_r2, ddof=1)),
                            "r2_min": float(np.min(s_r2)),
                            "r2_max": float(np.max(s_r2)),
                            "mae_mean": float(np.mean(s_mae)),
                            "spearman_mean": float(np.mean(s_rho)),
                            "margin_std_mean": float(np.mean(s_ms)),
                            "margin_std_sd": float(np.std(s_ms, ddof=1)),
                            "margin_std_min": float(np.min(s_ms)),
                            "margin_std_max": float(np.max(s_ms)),
                            "margin_grd_mean": float(np.mean(s_mg)),
                            "best_null_seed0": "PER_BLOCK_MAX",
                            "best_null_r2_mean": float(np.mean(s_bn)),
                            "offset_mean": np.nan,
                            "pos_blocks_min": int(np.min(s_pos)),
                            "pos_blocks_max": int(np.max(s_pos)),
                        }
                    )

    for f in ALL_FAMILIES:
        fid = f"family_cold/{f}"
        sub_f = df_fam_combined[df_fam_combined["fold_id"] == fid]
        null_by_seed = {}
        null_grd_by_seed = {}
        best_null_s0 = ""
        for s in SEEDS:
            ss = sub_f[sub_f["seed"] == s]
            ns = {
                nu: std_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            ngs = {
                nu: grd_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            bn = max(NULL_MODELS_TUNED, key=lambda k: ns[k])
            if s == 0:
                best_null_s0 = bn
            null_by_seed[s] = ns[bn]
            fg = [v for v in ngs.values() if np.isfinite(v)]
            null_grd_by_seed[s] = max(fg) if fg else np.nan

        for m in ALL_COMP3D_MODELS:
            sm = sub_f[sub_f["model"] == m]
            r2s, maes, rhos, offs, m_stds, m_grds = [], [], [], [], [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                yt, yp = sms["y_true"].values, sms["y_pred"].values
                rv = std_r2(yt, yp)
                r2s.append(rv)
                maes.append(float(mean_absolute_error(yt, yp)))
                rhos.append(safe_spearman(yt, yp))
                offs.append(float(np.mean(yt - yp)))
                m_stds.append(rv - null_by_seed[s])
                m_grds.append(rv - null_grd_by_seed[s])
            proto_summary_rows.append(
                {
                    "regime": "family_cold",
                    "unit": FAMILY_DISPLAY[f],
                    "model": m,
                    "n_appearances": int(len(sm[sm["seed"] == 0])),
                    "r2_mean": float(np.mean(r2s)),
                    "r2_sd": float(np.std(r2s, ddof=1)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                    "spearman_mean": float(np.mean(rhos)),
                    "margin_std_mean": float(np.mean(m_stds)),
                    "margin_std_sd": float(np.std(m_stds, ddof=1)),
                    "margin_std_min": float(np.min(m_stds)),
                    "margin_std_max": float(np.max(m_stds)),
                    "margin_grd_mean": float(np.mean(m_grds)),
                    "best_null_seed0": best_null_s0,
                    "best_null_r2_mean": float(np.mean(list(null_by_seed.values()))),
                    "offset_mean": float(np.mean(offs)),
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                }
            )

    df_internal_all = add_baseline_deltas(
        pd.concat([df_rev_summary, pd.DataFrame(proto_summary_rows)], ignore_index=True),
        ["regime", "unit"],
    )

    # Low-similarity applicability-domain strata (<0.4, 0.4-0.6, >=0.6)
    dc = df_can_combined[df_can_combined["regime"] == "double_cold"].copy()
    dc["sim_bin"] = pd.cut(
        dc["max_pair_sim"],
        bins=[-0.01, 0.4, 0.6, 1.01],
        labels=["<0.4", "0.4-0.6", ">=0.6"],
        right=False,
    )
    ls_models = [
        "PAIR_RF",
        "3D_pair_RF",
        "XGB_pair",
        "LGBM_pair",
        "GINE",
        "AttentiveFP",
        "sim_knn_k5",
        "sim_knn_tuned",
        "additive",
    ] + ALL_COMP3D_MODELS
    ls_rows = []
    for bname in ["<0.4", "0.4-0.6", ">=0.6"]:
        sb = dc[dc["sim_bin"] == bname]
        for m in ls_models:
            sm = sb[sb["model"] == m]
            r2s, maes = [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                r2s.append(std_r2(sms["y_true"].values, sms["y_pred"].values))
                maes.append(float(mean_absolute_error(sms["y_true"].values, sms["y_pred"].values)))
            ls_rows.append(
                {
                    "scope": "sim_stratum",
                    "group": bname,
                    "model": m,
                    "n_appearances": int(len(sm[sm["seed"] == 0])),
                    "r2_mean": float(np.mean(r2s)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                }
            )
    low = dc[dc["max_pair_sim"] < 0.4]
    for fam_disp in sorted(low["family_display"].unique()):
        sf = low[low["family_display"] == fam_disp]
        n_f = int(len(sf[(sf["model"] == "PAIR_RF") & (sf["seed"] == 0)]))
        if n_f < 15:
            continue
        for m in ls_models:
            sm = sf[sf["model"] == m]
            r2s, maes = [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                r2s.append(std_r2(sms["y_true"].values, sms["y_pred"].values))
                maes.append(float(mean_absolute_error(sms["y_true"].values, sms["y_pred"].values)))
            ls_rows.append(
                {
                    "scope": "low_sim_lt0.4_by_family",
                    "group": fam_disp,
                    "model": m,
                    "n_appearances": n_f,
                    "r2_mean": float(np.mean(r2s)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                }
            )
    df_lowsim = add_baseline_deltas(pd.DataFrame(ls_rows), ["scope", "group"])
    write_cache_frame(df_lowsim, RESULTS_DIR / "comp3d_low_sim_summary.csv")

    # Also append sim_stratum rows into comp3d_internal_summary.csv so a single read of internal_summary includes <0.4
    ls_for_int = []
    for _, r in df_lowsim[df_lowsim["scope"] == "sim_stratum"].iterrows():
        ls_for_int.append(
            {
                "regime": "double_cold_sim_stratum",
                "unit": str(r["group"]),
                "model": str(r["model"]),
                "n_appearances": int(r["n_appearances"]),
                "r2_mean": float(r["r2_mean"]),
                "r2_sd": np.nan,
                "r2_min": float(r["r2_min"]),
                "r2_max": float(r["r2_max"]),
                "mae_mean": float(r["mae_mean"]),
                "spearman_mean": np.nan,
                "margin_std_mean": np.nan,
                "margin_std_sd": np.nan,
                "margin_std_min": np.nan,
                "margin_std_max": np.nan,
                "margin_grd_mean": np.nan,
                "best_null_seed0": "",
                "best_null_r2_mean": np.nan,
                "offset_mean": np.nan,
                "pos_blocks_min": np.nan,
                "pos_blocks_max": np.nan,
                "delta_r2_vs_pair_rf": r["delta_r2_vs_pair_rf"],
                "delta_r2_vs_2d_proxy": r["delta_r2_vs_2d_proxy"],
            }
        )
    df_internal_out = pd.concat(
        [df_internal_all, pd.DataFrame(ls_for_int)], ignore_index=True
    )
    write_cache_frame(df_internal_out, RESULTS_DIR / "comp3d_internal_summary.csv")

    df_boot = run_paired_bootstrap(df_can_combined, B=3000)
    write_cache_frame(df_boot, RESULTS_DIR / "comp3d_paired_bootstrap.csv")

    print("[Stage 5] Auditing six parent conformers against the ledger and pinned benchmark SDFs", flush=True)
    df_macro = audit_macrocycles(df_led, data["cond"])
    write_cache_frame(df_macro, RESULTS_DIR / "comp3d_macrocycle_fidelity.csv")
    rep_path = write_report(
        df_led, df_internal_all, df_lowsim, df_external_all, df_boot, df_fi, df_macro,
    )
    print(
        f"[DONE] 3D Complementarity finished cleanly in {time.perf_counter() - t_start:.1f}s -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
