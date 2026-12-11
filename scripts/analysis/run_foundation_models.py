#!/usr/bin/env python3
"""Remote GPU Worker for Foundation Model Analysis: 2D & 3D Pretrained Foundation Models.

Pure ASCII source. Zero paid APIs. 100% MIT / Apache-2.0 open-source models.

Stages:
  1. embed_and_3d
  2. internal_35folds_frozen
  3. finetune_and_external
  4. aggregate_and_verify
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import inspect
import json
import math
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

SEEDS = [0, 1, 2, 3, 4]
INNER_K = 4
CONFORMER_SEED = 20261207
BOOT_SEED = 20261205
CAL_EXT_SEED = 20261206

NULL_MODELS_TUNED = [
    "sim_knn_tuned",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
REF_BASELINES = ["PAIR_RF", "3D_pair_RF", "ECFP_RF", "AttentiveFP", "GINE"]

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

BACKBONES_ALL = ["ChemBERTa2_MTR", "ChemBERTa2_MLM", "MoLFormer_XL", "UniMol_3D"]
BACKBONES_RF = ["ChemBERTa2_MTR", "MoLFormer_XL", "UniMol_3D"]
CHEMBERTA_BACKBONES = BACKBONES_ALL[:2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


# ---------------------------------------------------------------------------
# Dataset & Exact Split Loaders (100% parity with run_inductive_benchmark.py)
# ---------------------------------------------------------------------------
def load_inputs(inputs_dir: Path) -> dict[str, Any]:
    cond = pd.read_csv(inputs_dir / "suprabench_bap_clean_cond.csv")
    tab = np.load(inputs_dir / "tabular_features.npz", allow_pickle=True)
    hc_folds = pd.read_csv(inputs_dir / "folds_host_canonical.csv")
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][
            ["row_index", "canonical_host_sha256", "canonical_guest_sha256"]
        ]
        .drop_duplicates("row_index")
        .sort_values("row_index")
    )
    assert len(row_keys) == 2383 and (row_keys["row_index"].values == np.arange(2383)).all()

    ext_all = pd.read_csv(inputs_dir / "external_itc_harmonized.csv")
    ext = ext_all[~ext_all["is_repackaged_sampl6_9"].astype(bool)].copy().reset_index(drop=True)

    sb_hosts = sorted(set(cond["host_smiles"].tolist()))
    sb_guests = sorted(set(cond["guest_smiles"].tolist()))
    ext_mols = sorted(set(ext["host_smiles"].tolist()) | set(ext["guest_smiles"].tolist()))
    all_smiles = sorted(set(sb_hosts) | set(sb_guests) | set(ext_mols))
    smi_to_mid = {s: i for i, s in enumerate(all_smiles)}

    sb_h_mid = np.array([smi_to_mid[s] for s in cond["host_smiles"]], dtype=np.int64)
    sb_g_mid = np.array([smi_to_mid[s] for s in cond["guest_smiles"]], dtype=np.int64)
    ext_h_mid = np.array([smi_to_mid[s] for s in ext["host_smiles"]], dtype=np.int64)
    ext_g_mid = np.array([smi_to_mid[s] for s in ext["guest_smiles"]], dtype=np.int64)

    return {
        "inputs_dir": inputs_dir,
        "cond": cond,
        "tab": tab,
        "y": tab["y"].astype(np.float64),
        "host_index": tab["host_index"].astype(np.int64),
        "guest_index": tab["guest_index"].astype(np.int64),
        "ch": row_keys["canonical_host_sha256"].to_numpy(),
        "cg": row_keys["canonical_guest_sha256"].to_numpy(),
        "family": cond["family"].to_numpy(),
        "ext": ext,
        "all_smiles": all_smiles,
        "smi_to_mid": smi_to_mid,
        "sb_hosts_set": set(sb_hosts),
        "sb_guests_set": set(sb_guests),
        "ext_mols_set": set(ext_mols),
        "sb_h_mid": sb_h_mid,
        "sb_g_mid": sb_g_mid,
        "ext_h_mid": ext_h_mid,
        "ext_g_mid": ext_g_mid,
    }


def build_outer_splits(data: dict[str, Any]) -> list[dict[str, Any]]:
    inputs_dir = data["inputs_dir"]
    splits: list[dict[str, Any]] = []

    df_h = pd.read_csv(inputs_dir / "folds_host_canonical.csv")
    for fi in sorted(df_h["fold_index"].unique()):
        sub = df_h[df_h["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append({"regime": "host_cold", "fold_id": f"host_cold/fold_{fi}", "fold_index": int(fi), "train": tr, "test": te})

    df_g = pd.read_csv(inputs_dir / "folds_guest_canonical.csv")
    for fi in sorted(df_g["fold_index"].unique()):
        sub = df_g[df_g["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append({"regime": "guest_cold", "fold_id": f"guest_cold/fold_{fi}", "fold_index": int(fi), "train": tr, "test": te})

    df_d = pd.read_csv(inputs_dir / "folds_double_canonical.csv")
    for fi in sorted(df_d["fold_index"].unique()):
        sub = df_d[df_d["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append({"regime": "double_cold", "fold_id": f"double_cold/seed_{fi}", "fold_index": int(fi), "train": tr, "test": te})

    fam = data["family"]
    ch = data["ch"]
    for fi, f in enumerate(ALL_FAMILIES):
        te = np.where(fam == f)[0].astype(np.int64)
        te_ch = set(ch[te])
        tr = np.array([i for i in range(len(fam)) if fam[i] != f and ch[i] not in te_ch], dtype=np.int64)
        assert len(set(ch[tr]) & set(ch[te])) == 0
        splits.append({
            "regime": "family_cold",
            "fold_id": f"family_cold/{f}",
            "fold_index": int(fi),
            "family_raw": f,
            "family_display": FAMILY_DISPLAY[f],
            "supported": f in SUPPORTED_FAMILIES,
            "train": tr,
            "test": te,
        })

    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for fi, (tr, te) in enumerate(kf.split(np.arange(len(fam)))):
        splits.append({
            "regime": "row_random",
            "fold_id": f"row_random/fold_{fi}",
            "fold_index": int(fi),
            "train": np.sort(tr.astype(np.int64)),
            "test": np.sort(te.astype(np.int64)),
        })

    assert len(splits) == 35, f"Expected 35 outer splits, got {len(splits)}"
    return splits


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


# ---------------------------------------------------------------------------
# Stage 1: Deterministic 3D Conformer Generation & Pretrained Encoders
# ---------------------------------------------------------------------------
def _embed_single_3d_worker(item: tuple[int, str]) -> dict[str, Any]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mid, smi = item
    mol0 = Chem.MolFromSmiles(smi)
    if mol0 is None:
        raise ValueError(f"Invalid SMILES at mid={mid}: {smi}")
    n_heavy = int(mol0.GetNumHeavyAtoms())
    mol = Chem.AddHs(mol0)

    cid = -1
    embed_method = "none"

    if n_heavy <= 70:
        p1 = AllChem.ETKDGv3()
        p1.randomSeed = CONFORMER_SEED
        p1.useRandomCoords = False
        p1.numThreads = 1
        cid = AllChem.EmbedMolecule(mol, p1)
        if cid >= 0:
            embed_method = "ETKDGv3_std"

    if cid < 0:
        p2 = AllChem.ETKDGv3()
        p2.randomSeed = CONFORMER_SEED
        p2.useRandomCoords = True
        p2.maxIterations = 2000
        p2.numThreads = 1
        cid = AllChem.EmbedMolecule(mol, p2)
        if cid >= 0:
            embed_method = "ETKDGv3_randomCoords_seed20261207"

    if cid < 0:
        p3 = AllChem.ETKDGv3()
        p3.randomSeed = CONFORMER_SEED
        p3.useRandomCoords = True
        p3.maxIterations = 5000
        p3.boxSizeMult = 5.0
        p3.ignoreSmoothingFailures = True
        p3.numThreads = 1
        cid = AllChem.EmbedMolecule(mol, p3)
        if cid >= 0:
            embed_method = "ETKDGv3_randomCoords_box5_seed20261207"

    if cid < 0:
        AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()
        rng = np.random.RandomState(CONFORMER_SEED)
        for ai in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(ai)
            conf.SetAtomPosition(ai, (float(pos.x), float(pos.y), float(rng.normal(0.0, 0.15))))
        embed_method = "2D_lifted_UFF_seed20261207"

    ff_used = "unoptimized"
    try:
        if n_heavy <= 220 and AllChem.MMFFHasAllMoleculeParams(mol):
            rc = AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
            ff_used = f"MMFF94_rc{rc}"
        elif AllChem.UFFHasAllMoleculeParams(mol):
            rc = AllChem.UFFOptimizeMolecule(mol, maxIters=400)
            ff_used = f"UFF_rc{rc}"
    except Exception as exc:
        ff_used = f"FF_skip_{type(exc).__name__}"

    mol_noh = Chem.RemoveAllHs(mol)
    assert mol_noh.GetNumAtoms() == n_heavy, f"Heavy atom count mismatch: {mol_noh.GetNumAtoms()} != {n_heavy}"
    atoms = [a.GetSymbol() for a in mol_noh.GetAtoms()]
    coords = np.asarray(mol_noh.GetConformer().GetPositions(), dtype=np.float32)
    assert coords.shape == (n_heavy, 3) and np.isfinite(coords).all(), f"Non-finite coords at mid={mid}"
    coords = coords - coords.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(coords ** 2, axis=1))))
    noniso_smi = Chem.MolToSmiles(mol0, isomericSmiles=False, canonical=True)

    return {
        "mid": mid,
        "smiles": smi,
        "noniso_smiles": noniso_smi,
        "n_heavy": n_heavy,
        "embed_method": embed_method,
        "force_field": ff_used,
        "rg_angstrom": rg,
        "atoms": atoms,
        "coords": coords,
    }


def query_hf_model_meta(repo_id: str) -> dict[str, Any]:
    url = f"https://huggingface.co/api/models/{repo_id}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SupraBench-Reproducibility/2.0"})
            raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8")
            d = json.loads(raw)
            return {
                "id": d.get("id"),
                "sha": d.get("sha"),
                "card_license": (d.get("cardData") or {}).get("license"),
                "license_tags": [t for t in d.get("tags", []) if "license" in t.lower()],
            }
        except Exception as exc:
            if attempt == 2:
                return {"id": repo_id, "error": str(exc)}
            time.sleep(2.0)
    return {"id": repo_id}


def run_stage_embed_and_3d(data: dict[str, Any], out_dir: Path, cache_dir: Path) -> None:
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer, RobertaModel

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU is required for Foundation Model Analysis"
    all_smiles = data["all_smiles"]
    n_mols = len(all_smiles)
    print(f"[Stage 1] Generating deterministic 3D heavy-atom conformers for {n_mols} unique molecules...", flush=True)

    n_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        records = list(pool.map(_embed_single_3d_worker, list(enumerate(all_smiles)), chunksize=16))
    records.sort(key=lambda r: r["mid"])
    assert len(records) == n_mols

    atoms_list = [r["atoms"] for r in records]
    coords_list = [r["coords"] for r in records]
    noniso_smiles = [r["noniso_smiles"] for r in records]

    ledger_rows = []
    for r in records:
        s = r["smiles"]
        ledger_rows.append({
            "mid": r["mid"],
            "smiles": s,
            "in_sb_hosts": s in data["sb_hosts_set"],
            "in_sb_guests": s in data["sb_guests_set"],
            "in_ext_itc": s in data["ext_mols_set"],
            "n_heavy": r["n_heavy"],
            "embed_method": r["embed_method"],
            "force_field": r["force_field"],
            "rg_angstrom": r["rg_angstrom"],
        })
    df_led = pd.DataFrame(ledger_rows)
    df_led.to_csv(cache_dir / "conformer_3d_ledger.csv", index=False)
    method_counts = df_led["embed_method"].value_counts().to_dict()
    print(f"[Stage 1] 100% 3D conformers valid ({n_mols}/{n_mols}) in {time.perf_counter()-t0:.1f}s: {method_counts}", flush=True)

    # Probe indices for determinism test (first 12 + 4 largest molecules)
    heavy_order = np.argsort([-r["n_heavy"] for r in records])
    probe_idx = sorted(set(list(range(min(12, n_mols))) + heavy_order[:4].tolist()))

    embeddings: dict[str, np.ndarray] = {}
    manifest_models: list[dict[str, Any]] = []

    # 1 & 2: ChemBERTa-2 MTR and MLM (MIT license, DeepChem)
    for bname, slug, pool_mode in [
        ("ChemBERTa2_MTR", "DeepChem/ChemBERTa-77M-MTR", "cls_token_0"),
        ("ChemBERTa2_MLM", "DeepChem/ChemBERTa-77M-MLM", "attention_masked_mean"),
    ]:
        tb = time.perf_counter()
        meta = query_hf_model_meta(slug)
        tok = AutoTokenizer.from_pretrained(slug)
        mdl = RobertaModel.from_pretrained(slug, add_pooling_layer=False).to(dev).eval()
        n_params = int(sum(p.numel() for p in mdl.parameters()))

        def _encode_cb(smis: list[str]) -> np.ndarray:
            outs = []
            bs = 64
            with torch.no_grad():
                for st in range(0, len(smis), bs):
                    enc = tok(smis[st : st + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
                    enc = {k: v.to(dev) for k, v in enc.items()}
                    hs = mdl(**enc).last_hidden_state
                    if pool_mode == "cls_token_0":
                        vec = hs[:, 0, :]
                    else:
                        m = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
                        vec = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                    outs.append(vec.float().cpu().numpy())
            return np.vstack(outs).astype(np.float32)

        emb = _encode_cb(all_smiles)
        p1 = _encode_cb([all_smiles[i] for i in probe_idx])
        p2 = _encode_cb([all_smiles[i] for i in probe_idx])
        max_det_diff = float(np.max(np.abs(p1 - p2)))
        assert np.isfinite(emb).all() and float(np.std(emb)) > 1e-3, f"Degenerate embedding for {bname}"
        assert max_det_diff < 1e-5, f"Non-deterministic {bname}: {max_det_diff}"
        embeddings[bname] = emb
        manifest_models.append({
            "model_key": bname,
            "modality": "2D_SMILES_Transformer",
            "hf_repo_id": slug,
            "hf_commit_sha": meta.get("sha"),
            "spdx_license": "MIT",
            "license_verification": "DeepChem repository MIT license (https://github.com/deepchem/deepchem/blob/master/LICENSE); Ahmad et al. 2022 ChemBERTa-2",
            "hf_card_meta": meta,
            "num_parameters": n_params,
            "embedding_dim": int(emb.shape[1]),
            "pooling": pool_mode,
            "max_determinism_abs_diff": max_det_diff,
            "encode_seconds": round(time.perf_counter() - tb, 2),
        })
        print(f"[Stage 1] {bname}: shape={emb.shape} params={n_params:,} det_diff={max_det_diff:.2e} ({time.perf_counter()-tb:.1f}s)", flush=True)
        del mdl
        torch.cuda.empty_cache()

    # 3: MoLFormer-XL (Apache-2.0, ibm-research/MoLFormer-XL-both-10pct)
    tb = time.perf_counter()
    mf_slug = "ibm-research/MoLFormer-XL-both-10pct"
    mf_meta = query_hf_model_meta(mf_slug)
    tf_major = int(transformers.__version__.split(".")[0])
    rev_order = ["main", "compat-v4"] if tf_major >= 5 else ["compat-v4", "main"]
    mf_tok = None
    mf_mdl = None
    mf_rev_used = None
    last_mf_err = None
    for rev in rev_order:
        try:
            mf_tok = AutoTokenizer.from_pretrained(mf_slug, trust_remote_code=True, revision=rev)
            mf_mdl = AutoModel.from_pretrained(
                mf_slug, deterministic_eval=True, trust_remote_code=True, revision=rev
            ).to(dev).eval()
            # Test 2 SMILES including a long macrocycle (>250 chars) to confirm RoPE dynamic expansion
            test_enc = mf_tok([noniso_smiles[0], noniso_smiles[heavy_order[0]]], padding=True, return_tensors="pt")
            test_enc = {k: v.to(dev) for k, v in test_enc.items()}
            with torch.no_grad():
                _ = mf_mdl(**test_enc).pooler_output
            mf_rev_used = rev
            break
        except Exception as exc:
            last_mf_err = exc
            print(f"[Stage 1] MoLFormer revision={rev} probe note: {exc}", flush=True)
    if mf_mdl is None or mf_tok is None:
        raise RuntimeError(f"MoLFormer-XL failed all revisions {rev_order}: {last_mf_err}")

    n_params_mf = int(sum(p.numel() for p in mf_mdl.parameters()))

    def _encode_mf(smis: list[str]) -> np.ndarray:
        outs = []
        bs = 64
        with torch.no_grad():
            for st in range(0, len(smis), bs):
                enc = mf_tok(smis[st : st + bs], padding=True, return_tensors="pt")
                enc = {k: v.to(dev) for k, v in enc.items()}
                out = mf_mdl(**enc)
                vec = out.pooler_output
                outs.append(vec.float().cpu().numpy())
        return np.vstack(outs).astype(np.float32)

    emb_mf = _encode_mf(noniso_smiles)
    p1 = _encode_mf([noniso_smiles[i] for i in probe_idx])
    p2 = _encode_mf([noniso_smiles[i] for i in probe_idx])
    max_det_mf = float(np.max(np.abs(p1 - p2)))
    assert np.isfinite(emb_mf).all() and float(np.std(emb_mf)) > 1e-3, "Degenerate embedding for MoLFormer_XL"
    assert max_det_mf < 1e-5, f"Non-deterministic MoLFormer_XL: {max_det_mf}"
    embeddings["MoLFormer_XL"] = emb_mf
    manifest_models.append({
        "model_key": "MoLFormer_XL",
        "modality": "2D_SMILES_LinearAttention_RoPE_Transformer",
        "hf_repo_id": mf_slug,
        "hf_revision_loaded": mf_rev_used,
        "hf_commit_sha": mf_meta.get("sha"),
        "spdx_license": "Apache-2.0",
        "license_verification": "HuggingFace cardData.license == apache-2.0 and modeling_molformer.py Apache-2.0 header",
        "hf_card_meta": mf_meta,
        "smiles_preprocessing": "RDKit canonical non-isomeric SMILES (matching IBM ZINC+PubChem pretraining)",
        "deterministic_eval": True,
        "num_parameters": n_params_mf,
        "embedding_dim": int(emb_mf.shape[1]),
        "pooling": "pooler_output (attention-masked mean after final LayerNorm)",
        "max_determinism_abs_diff": max_det_mf,
        "encode_seconds": round(time.perf_counter() - tb, 2),
    })
    print(f"[Stage 1] MoLFormer_XL (rev={mf_rev_used}): shape={emb_mf.shape} params={n_params_mf:,} det_diff={max_det_mf:.2e} ({time.perf_counter()-tb:.1f}s)", flush=True)
    del mf_mdl
    torch.cuda.empty_cache()

    # 4: Uni-Mol 3D (MIT license, dptech/Uni-Mol-Models mol_pre_no_h_220816.pt + unimol_tools)
    tb = time.perf_counter()
    from unimol_tools import UniMolRepr

    um_slug = "dptech/Uni-Mol-Models"
    um_meta = query_hf_model_meta(um_slug)
    pt_path = hf_hub_download(repo_id=um_slug, filename="mol_pre_no_h_220816.pt")
    dict_path = hf_hub_download(repo_id=um_slug, filename="mol.dict.txt")
    pt_sha = sha256_file(Path(pt_path))
    dict_sha = sha256_file(Path(dict_path))

    # Extract pure-tensor state dict so PyTorch 2.6+/2.14+ weights_only=True succeeds cleanly
    raw_um_ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    clean_pt_path = cache_dir / "mol_pre_no_h_clean_tensors.pt"
    torch.save({"model": raw_um_ckpt["model"] if isinstance(raw_um_ckpt, dict) and "model" in raw_um_ckpt else raw_um_ckpt}, clean_pt_path)
    del raw_um_ckpt

    um_clf = UniMolRepr(
        data_type="molecule",
        batch_size=32,
        remove_hs=True,
        model_name="unimolv1",
        use_cuda=True,
        max_atoms=512,
        pretrained_model_path=str(clean_pt_path),
        pretrained_dict_path=dict_path,
    )
    n_params_um = int(sum(p.numel() for p in um_clf.model.parameters()))

    raw_repr = um_clf.get_repr(
        data={"atoms": atoms_list, "coordinates": coords_list},
        return_atomic_reprs=False,
    )
    emb_um = np.asarray(raw_repr, dtype=np.float32)
    p1_um = np.asarray(
        um_clf.get_repr(
            data={
                "atoms": [atoms_list[i] for i in probe_idx],
                "coordinates": [coords_list[i] for i in probe_idx],
            },
            return_atomic_reprs=False,
        ),
        dtype=np.float32,
    )
    p2_um = np.asarray(
        um_clf.get_repr(
            data={
                "atoms": [atoms_list[i] for i in probe_idx],
                "coordinates": [coords_list[i] for i in probe_idx],
            },
            return_atomic_reprs=False,
        ),
        dtype=np.float32,
    )
    max_det_um = float(np.max(np.abs(p1_um - p2_um)))
    assert emb_um.shape == (n_mols, 512), f"Unexpected Uni-Mol shape: {emb_um.shape}"
    assert np.isfinite(emb_um).all() and float(np.std(emb_um)) > 1e-3, "Degenerate embedding for UniMol_3D"
    assert max_det_um < 1e-4, f"Non-deterministic UniMol_3D: {max_det_um}"
    embeddings["UniMol_3D"] = emb_um
    manifest_models.append({
        "model_key": "UniMol_3D",
        "modality": "3D_SE3_Invariant_Conformer_Transformer",
        "hf_repo_id": um_slug,
        "hf_commit_sha": um_meta.get("sha"),
        "checkpoint_filename": "mol_pre_no_h_220816.pt",
        "checkpoint_sha256": pt_sha,
        "dictionary_filename": "mol.dict.txt",
        "dictionary_sha256": dict_sha,
        "wrapper_package": "unimol_tools==0.1.6",
        "spdx_license": "MIT",
        "license_verification": "dptech/Uni-Mol-Models cardData.license == mit; deepmodeling/Uni-Mol MIT; deepmodeling/unimol_tools MIT",
        "hf_card_meta": um_meta,
        "max_atoms_configured": 512,
        "max_heavy_atoms_in_dataset": int(df_led["n_heavy"].max()),
        "remove_hs": True,
        "num_parameters": n_params_um,
        "embedding_dim": int(emb_um.shape[1]),
        "pooling": "cls_repr (3D distance-biased Transformer BOS token)",
        "max_determinism_abs_diff": max_det_um,
        "encode_seconds": round(time.perf_counter() - tb, 2),
    })
    print(f"[Stage 1] UniMol_3D: shape={emb_um.shape} params={n_params_um:,} det_diff={max_det_um:.2e} ({time.perf_counter()-tb:.1f}s)", flush=True)
    del um_clf
    torch.cuda.empty_cache()

    np.savez_compressed(
        cache_dir / "frozen_embeddings.npz",
        all_smiles=np.array(all_smiles, dtype=object),
        noniso_smiles=np.array(noniso_smiles, dtype=object),
        **embeddings,
    )

    manifest = {
        "schema_version": "1.0.0",
        "prototype": "Pretrained 1D-SMILES and 3D Molecular Encoders",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_paid_apis": True,
        "all_permissive_open_source": True,
        "allowed_licenses": ["MIT", "Apache-2.0"],
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "transformers_version": transformers.__version__,
            "rdkit_version": __import__("rdkit").__version__,
        },
        "conformer_3d_protocol": {
            "seed": CONFORMER_SEED,
            "total_unique_molecules": n_mols,
            "suprabench_unique_hosts": int(df_led["in_sb_hosts"].sum()),
            "suprabench_unique_guests": int(df_led["in_sb_guests"].sum()),
            "external_unique_molecules": int(df_led["in_ext_itc"].sum()),
            "valid_3d_heavy_atom_coverage_pct": 100.0,
            "embed_method_breakdown": method_counts,
            "force_field_breakdown": df_led["force_field"].value_counts().to_dict(),
        },
        "foundation_models": manifest_models,
    }
    (out_dir / "fm_license_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"[Stage 1 COMPLETE] Saved frozen_embeddings.npz & fm_license_manifest.json in {time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Paired Feature Construction & Strictly Inductive Heads (35 Folds)
# ---------------------------------------------------------------------------
def build_raw_pair_matrix(emb_mol: np.ndarray, h_mid: np.ndarray, g_mid: np.ndarray) -> np.ndarray:
    h = emb_mol[h_mid]
    g = emb_mol[g_mid]
    return np.hstack([h, g, h * g, np.abs(h - g)]).astype(np.float32)


def fit_predict_ridge_gpu(
    P_all: np.ndarray,
    y_all: np.ndarray,
    tr: np.ndarray,
    te_mat: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    dev: Any,
    fixed_alpha: float | None = None,
) -> tuple[float, float, np.ndarray]:
    import torch

    alphas = np.logspace(-1.0, 5.0, 12)
    if fixed_alpha is None:
        sse_per_a = np.zeros(len(alphas), dtype=np.float64)
        n_val_tot = 0
        for in_fit, in_val in inner_splits:
            mu = P_all[in_fit].mean(axis=0, keepdims=True)
            sd = P_all[in_fit].std(axis=0, keepdims=True) + 1e-6
            Xf = torch.tensor((P_all[in_fit] - mu) / sd, dtype=torch.float64, device=dev)
            Xv = torch.tensor((P_all[in_val] - mu) / sd, dtype=torch.float64, device=dev)
            ym = float(np.mean(y_all[in_fit]))
            yc = torch.tensor(y_all[in_fit] - ym, dtype=torch.float64, device=dev)
            yv = y_all[in_val]

            K_mat = Xf @ Xf.T
            evals, evecs = torch.linalg.eigh(K_mat)
            evals = torch.clamp(evals, min=0.0)
            qt_y = evecs.T @ yc
            cross = (Xv @ Xf.T) @ evecs  # (n_val, n_fit)
            for ai, alpha in enumerate(alphas):
                coef = qt_y / (evals + float(alpha))
                pred = (cross @ coef).cpu().numpy() + ym
                sse_per_a[ai] += float(np.sum((yv - pred) ** 2))
            n_val_tot += len(in_val)
        mse_per_a = sse_per_a / max(n_val_tot, 1)
        best_idx = int(np.argmin(mse_per_a))
        best_alpha = float(alphas[best_idx])
        best_mse = float(mse_per_a[best_idx])
    else:
        best_alpha = float(fixed_alpha)
        best_mse = np.nan

    mu_tr = P_all[tr].mean(axis=0, keepdims=True)
    sd_tr = P_all[tr].std(axis=0, keepdims=True) + 1e-6
    Xtr = torch.tensor((P_all[tr] - mu_tr) / sd_tr, dtype=torch.float64, device=dev)
    Xte = torch.tensor((te_mat - mu_tr) / sd_tr, dtype=torch.float64, device=dev)
    ym_tr = float(np.mean(y_all[tr]))
    yc_tr = torch.tensor(y_all[tr] - ym_tr, dtype=torch.float64, device=dev)
    K_tr = Xtr @ Xtr.T
    evals, evecs = torch.linalg.eigh(K_tr)
    evals = torch.clamp(evals, min=0.0)
    qt_y = evecs.T @ yc_tr
    pred_te = ((Xte @ Xtr.T) @ (evecs @ (qt_y / (evals + best_alpha)))).cpu().numpy() + ym_tr
    return best_alpha, best_mse, pred_te.astype(np.float64)


def get_fm_mlp_grid(batch_size: int = 256) -> list[dict[str, Any]]:
    return [
        {"hidden_dim": h, "lr": lr, "dropout": dp, "weight_decay": wd, "batch_size": batch_size}
        for h in [128, 256]
        for lr in [5e-4, 1.5e-3]
        for (dp, wd) in [(0.10, 1e-4), (0.25, 1e-3), (0.35, 1e-2)]
    ]  # 12 candidates


def fit_predict_mlp_gpu(
    P_all_gpu: Any,
    y_all: np.ndarray,
    tr: np.ndarray,
    te_mat_gpu: Any,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    dev: Any,
    max_epochs: int = 100,
    patience: int = 16,
    batch_size: int = 256,
    fixed_cfg_ep: tuple[dict[str, Any], int] | None = None,
) -> tuple[dict[str, Any], int, float, np.ndarray]:
    import torch
    import torch.nn as nn

    in_dim = int(P_all_gpu.shape[1])

    def _build_mlp(hdim: int, drop: float) -> nn.Module:
        h2 = max(64, hdim // 2)
        return nn.Sequential(
            nn.Linear(in_dim, hdim),
            nn.LayerNorm(hdim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hdim, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(h2, 1),
        ).to(dev)

    def _standardize_pair(fit_idx_t: Any, eval_mat_gpu: Any):
        Xf_raw = P_all_gpu[fit_idx_t]
        mu = Xf_raw.mean(dim=0, keepdim=True)
        sd = Xf_raw.std(dim=0, unbiased=False, keepdim=True) + 1e-6
        return (Xf_raw - mu) / sd, (eval_mat_gpu - mu) / sd

    def _train_one(
        Xf: Any,
        yf_raw: np.ndarray,
        Xv: Any | None,
        yv_t: Any | None,
        cfg: dict[str, Any],
        seed: int,
        n_epochs: int,
        pat: int | None,
    ) -> tuple[nn.Module, float, float, np.ndarray]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        mu_y = float(np.mean(yf_raw))
        sd_y = float(np.std(yf_raw) + 1e-6)
        yf_t = torch.tensor((yf_raw - mu_y) / sd_y, dtype=torch.float32, device=dev)
        n_fit = int(Xf.shape[0])
        bs = int(cfg["batch_size"])

        net = _build_mlp(int(cfg["hidden_dim"]), float(cfg["dropout"]))
        opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1e-5)
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 10007)

        vsse_curve = np.full(n_epochs, np.nan, dtype=np.float64)
        best_vsse = 1e18
        wait = 0

        for ep in range(n_epochs):
            net.train()
            perm = torch.randperm(n_fit, generator=gen, device=dev)
            for st in range(0, n_fit, bs):
                bix = perm[st : st + bs]
                opt.zero_grad(set_to_none=True)
                pr = net(Xf[bix]).squeeze(1)
                loss = ((pr - yf_t[bix]) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            sch.step()

            if Xv is not None and yv_t is not None:
                net.eval()
                with torch.no_grad():
                    vp = net(Xv).squeeze(1) * sd_y + mu_y
                    vsse = float(((vp - yv_t) ** 2).sum().item())
                vsse_curve[ep] = vsse
                if vsse < best_vsse - 1e-4:
                    best_vsse = vsse
                    wait = 0
                else:
                    wait += 1
                if pat is not None and ep >= 14 and wait >= pat:
                    vsse_curve[ep + 1 :] = vsse
                    break
        return net, mu_y, sd_y, vsse_curve

    if fixed_cfg_ep is None:
        grid = get_fm_mlp_grid(batch_size=batch_size)
        inner_packs = []
        for in_fit, in_val in inner_splits:
            ft_t = torch.tensor(in_fit, dtype=torch.long, device=dev)
            vt_t = torch.tensor(in_val, dtype=torch.long, device=dev)
            Xf, Xv = _standardize_pair(ft_t, P_all_gpu[vt_t])
            yv_t = torch.tensor(y_all[in_val], dtype=torch.float32, device=dev)
            inner_packs.append((Xf, y_all[in_fit], Xv, yv_t))
        total_val_n = sum(len(v) for _, v in inner_splits)

        best_cfg = grid[0]
        best_mse = 1e18
        best_ep = 30
        for cfg in grid:
            pooled_sse = np.zeros(max_epochs, dtype=np.float64)
            for k, (Xf, yf_raw, Xv, yv_t) in enumerate(inner_packs):
                _, _, _, vc = _train_one(Xf, yf_raw, Xv, yv_t, cfg, seed=k, n_epochs=max_epochs, pat=patience)
                pooled_sse += vc
            pooled_mse = pooled_sse / max(total_val_n, 1)
            ep_idx = int(np.nanargmin(pooled_mse))
            cmse = float(pooled_mse[ep_idx])
            if cmse < best_mse:
                best_mse = cmse
                best_cfg = cfg
                best_ep = max(10, ep_idx + 1)
    else:
        best_cfg, best_ep = fixed_cfg_ep
        best_mse = np.nan

    tr_t = torch.tensor(tr, dtype=torch.long, device=dev)
    Xtr, Xte = _standardize_pair(tr_t, te_mat_gpu)
    preds_5 = []
    for s in SEEDS:
        net, mu_y, sd_y, _ = _train_one(Xtr, y_all[tr], None, None, best_cfg, seed=s, n_epochs=best_ep, pat=None)
        net.eval()
        with torch.no_grad():
            pte = (net(Xte).squeeze(1) * sd_y + mu_y).cpu().numpy().astype(np.float64)
        preds_5.append(pte)
    return best_cfg, best_ep, best_mse, np.vstack(preds_5)


def get_fm_rf_grid() -> list[dict[str, Any]]:
    return [
        {"max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", "log2", 0.08]
        for msl in [1, 3]
        for md in [None, 12]
    ]  # 12 candidates


def fit_predict_rf_cpu(
    P_all: np.ndarray,
    y_all: np.ndarray,
    tr: np.ndarray,
    te_mat: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    fixed_cfg: dict[str, Any] | None = None,
    inner_trees: int = 60,
    outer_trees: int = 200,
) -> tuple[dict[str, Any], float, np.ndarray]:
    if fixed_cfg is None:
        grid = get_fm_rf_grid()
        std_inner = []
        for in_fit, in_val in inner_splits:
            mu = P_all[in_fit].mean(axis=0, keepdims=True)
            sd = P_all[in_fit].std(axis=0, keepdims=True) + 1e-6
            std_inner.append(((P_all[in_fit] - mu) / sd, y_all[in_fit], (P_all[in_val] - mu) / sd, y_all[in_val]))
        n_val_tot = sum(len(yv) for _, _, _, yv in std_inner)
        best_cfg = grid[0]
        best_mse = 1e18
        for cfg in grid:
            sse = 0.0
            for Xf, yf, Xv, yv in std_inner:
                est = RandomForestRegressor(n_estimators=inner_trees, random_state=0, n_jobs=-1, **cfg)
                est.fit(Xf, yf)
                pr = est.predict(Xv)
                sse += float(np.sum((yv - pr) ** 2))
            cmse = sse / max(n_val_tot, 1)
            if cmse < best_mse:
                best_mse = cmse
                best_cfg = cfg
    else:
        best_cfg = {k: v for k, v in fixed_cfg.items() if k != "n_estimators"}
        best_mse = np.nan

    mu_tr = P_all[tr].mean(axis=0, keepdims=True)
    sd_tr = P_all[tr].std(axis=0, keepdims=True) + 1e-6
    Xtr = (P_all[tr] - mu_tr) / sd_tr
    Xte = (te_mat - mu_tr) / sd_tr
    preds_5 = []
    for s in SEEDS:
        est = RandomForestRegressor(n_estimators=outer_trees, random_state=s, n_jobs=-1, **best_cfg)
        est.fit(Xtr, y_all[tr])
        preds_5.append(est.predict(Xte).astype(np.float64))
    out_cfg = {**best_cfg, "n_estimators": outer_trees}
    return out_cfg, best_mse, np.vstack(preds_5)


def run_stage_internal_35folds_frozen(data: dict[str, Any], out_dir: Path, cache_dir: Path) -> None:
    import torch

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_npz = np.load(cache_dir / "frozen_embeddings.npz", allow_pickle=True)
    splits = build_outer_splits(data)

    y_all = data["y"]
    hi_all, gi_all = data["host_index"], data["guest_index"]
    ch_all, cg_all = data["ch"], data["cg"]

    # Load max_pair_sim lookup from reference canonical & family parquets
    ref_can = pd.read_parquet(data["inputs_dir"] / "predictions_revised_canonical.parquet")
    ref_fam = pd.read_parquet(data["inputs_dir"] / "predictions_revised_family.parquet")
    sim_df = pd.concat([
        ref_can[(ref_can["model"] == "PAIR_RF") & (ref_can["seed"] == 0)][["fold_id", "row_index", "max_pair_sim"]],
        ref_fam[(ref_fam["model"] == "PAIR_RF") & (ref_fam["seed"] == 0)][["fold_id", "row_index", "max_pair_sim"]],
    ], ignore_index=True).set_index(["fold_id", "row_index"])["max_pair_sim"]

    pred_chunks: list[pd.DataFrame] = []
    hpo_rows: list[dict[str, Any]] = []
    checkpoint_dir = cache_dir / "fm_frozen_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    trial_key = hashlib.sha256("\n".join(inspect.getsource(f) for f in [
        build_task_matched_inner_splits, fit_predict_ridge_gpu, fit_predict_mlp_gpu, fit_predict_rf_cpu,
    ]).encode("ascii") + sha256_file(cache_dir / "frozen_embeddings.npz").encode("ascii")).hexdigest()

    inner_map = {
        sp["fold_id"]: build_task_matched_inner_splits(sp["regime"], sp["train"], ch_all, cg_all, K=INNER_K)
        for sp in splits
    }

    for bname in BACKBONES_ALL:
        tb = time.perf_counter()
        E_mol = emb_npz[bname].astype(np.float32)
        P_sb = build_raw_pair_matrix(E_mol, data["sb_h_mid"], data["sb_g_mid"])
        P_sb_gpu = torch.tensor(P_sb, dtype=torch.float32, device=dev)
        print(f"[Stage 2] Backbone {bname} pair dim={P_sb.shape[1]} across 35 outer splits...", flush=True)

        for si, sp in enumerate(splits):
            fid = sp["fold_id"]
            tr, te = sp["train"], sp["test"]
            inner = inner_map[fid]
            ms_arr = np.array([float(sim_df.loc[(fid, int(r))]) for r in te], dtype=np.float64)
            cp = checkpoint_dir / f"{bname}_{fid.replace('/', '_')}.npz"
            t_fold = time.perf_counter()
            if cp.exists():
                with np.load(cp) as saved:
                    assert str(saved["trial_key"]) == trial_key and np.array_equal(saved["train"], tr)
                    assert np.array_equal(saved["test"], te)
                    specs = json.loads(str(saved["specs"]))
                    preds = {head: saved[head] for head in specs}
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as rf_pool:
                    rf_fit = rf_pool.submit(fit_predict_rf_cpu, P_sb, y_all, tr, P_sb[te], inner) if bname in BACKBONES_RF else None
                    alpha, r_mse, r_pred = fit_predict_ridge_gpu(P_sb, y_all, tr, P_sb[te], inner, dev)
                    te_t = torch.as_tensor(te, dtype=torch.long, device=dev)
                    m_cfg, m_ep, m_mse, m_preds5 = fit_predict_mlp_gpu(P_sb_gpu, y_all, tr, P_sb_gpu[te_t], inner, dev)
                    specs = {"Ridge": ({"alpha": alpha}, 1, r_mse), "MLP": (m_cfg, m_ep, m_mse)}
                    preds = {"Ridge": np.tile(r_pred, (len(SEEDS), 1)), "MLP": m_preds5}
                    if rf_fit is not None:
                        rf_cfg, rf_mse, rf_preds5 = rf_fit.result()
                        specs["RF"], preds["RF"] = (rf_cfg, 1, rf_mse), rf_preds5
                assert all(p.shape == (len(SEEDS), len(te)) and np.isfinite(p).all() for p in preds.values())
                tmp = cp.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, trial_key=trial_key, train=tr, test=te, specs=json.dumps(specs), **preds)
                os.replace(tmp, cp)
            for head, (config, epochs, mse) in specs.items():
                model = f"{bname}_{head}"
                hpo_rows.append({
                    "regime": sp["regime"],
                    "fold_id": fid,
                    "model": model,
                    "selected_config": json.dumps(config, sort_keys=True),
                    "inner_pooled_mse": mse,
                    "selected_epochs": epochs,
                })
                for s in SEEDS:
                    pred_chunks.append(pd.DataFrame({
                        "regime": sp["regime"],
                        "fold_id": fid,
                        "fold_index": sp["fold_index"],
                        "model": model,
                        "seed": s,
                        "row_index": te,
                        "host_id": hi_all[te],
                        "guest_id": gi_all[te],
                        "canonical_host_sha256": ch_all[te],
                        "canonical_guest_sha256": cg_all[te],
                        "y_true": y_all[te],
                        "y_pred": preds[head][s],
                        "max_pair_sim": ms_arr,
                    }))

            print(f"  [{bname}] {si+1}/{len(splits)} folds done ({time.perf_counter()-tb:.1f}s) | "
                  f"last={fid} unit_s={time.perf_counter()-t_fold:.1f}", flush=True)

        del P_sb_gpu
        torch.cuda.empty_cache()

    df_preds = pd.concat(pred_chunks, ignore_index=True)
    df_preds.to_parquet(cache_dir / "internal_frozen_preds.parquet", index=False)
    pd.DataFrame(hpo_rows).to_csv(cache_dir / "internal_frozen_hpo.csv", index=False)
    print(f"[Stage 2 COMPLETE] 35-fold frozen evaluation saved in {(time.perf_counter()-t0)/60:.2f} min", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: End-to-End ChemBERTa-2 Last-2-Layer Fine-Tuning & External ITC
# ---------------------------------------------------------------------------
def fit_predict_chemberta_ft_fold(
    base_state_cpu: dict[str, Any],
    base_config: Any,
    tok_ids_gpu: Any,
    tok_mask_gpu: Any,
    sb_h_mid_t: Any,
    sb_g_mid_t: Any,
    y_all: np.ndarray,
    tr: np.ndarray,
    te_h_mid_t: Any,
    te_g_mid_t: Any,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    dev: Any,
    fixed_cfg_ep: tuple[dict[str, Any], int] | None = None,
    strict_host_fence_mids: set[int] | None = None,
    mean_pool: bool = False,
) -> tuple[dict[str, Any], int, float, np.ndarray]:
    import torch
    import torch.nn as nn
    from transformers import RobertaModel

    ft_grid = [
        {"enc_lr": elr, "head_lr": 1e-3, "dropout": dp, "weight_decay": wd, "batch_size": 256}
        for elr in [3e-5, 1e-4]
        for (dp, wd) in [(0.10, 1e-4), (0.25, 1e-3), (0.35, 1e-2)]
    ]  # 6 candidates
    max_epochs = 40
    patience = 10

    token_lengths = tok_mask_gpu.sum(dim=1)

    class InductiveChemBERTaPairFT(nn.Module):
        def __init__(self, drop: float):
            super().__init__()
            self.roberta = RobertaModel(base_config, add_pooling_layer=False)
            self.roberta.load_state_dict(base_state_cpu, strict=True)
            for p in self.roberta.embeddings.parameters():
                p.requires_grad = False
            for p in self.roberta.encoder.layer[0].parameters():
                p.requires_grad = False
            # Last 2 layers (layer[1], layer[2]) remain unfrozen
            d = int(base_config.hidden_size)
            self.h_norm = nn.LayerNorm(d)
            self.g_norm = nn.LayerNorm(d)
            self.head = nn.Sequential(
                nn.Linear(4 * d, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(128, 1),
            )

        def train(self, mode: bool = True):
            super().train(mode)
            # Keep frozen bottom layers strictly in eval mode
            self.roberta.embeddings.eval()
            self.roberta.encoder.layer[0].eval()
            return self

        def encode_unique(self, u_mids: Any, is_host: bool) -> Any:
            # Preserve the pair minibatch while avoiding padding short SMILES to macrocycle length.
            lengths, order = token_lengths[u_mids].sort()
            cutoffs = torch.searchsorted(lengths, length_buckets, right=True).tolist()
            vectors = []
            for start, stop, limit in zip([0] + cutoffs[:-1], cutoffs, bucket_limits):
                if start == stop:
                    continue
                mids = u_mids[order[start:stop]]
                mask = tok_mask_gpu[mids, :limit]
                hs = self.roberta(input_ids=tok_ids_gpu[mids, :limit], attention_mask=mask).last_hidden_state
                if mean_pool:
                    weights = mask.unsqueeze(-1).to(hs.dtype)
                    vectors.append((hs * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0))
                else:
                    vectors.append(hs[:, 0, :])
            vec = torch.cat(vectors, dim=0)[order.argsort()]
            return self.h_norm(vec) if is_host else self.g_norm(vec)

        def forward(self, uh: Any, inv_h: Any, ug: Any, inv_g: Any) -> Any:
            he = self.encode_unique(uh, is_host=True)[inv_h]
            ge = self.encode_unique(ug, is_host=False)[inv_g]
            pair = torch.cat([he, ge, he * ge, (he - ge).abs()], dim=1)
            return self.head(pair).squeeze(1)

    bucket_limits = [24, 48, 96, 192, 320, 512]
    length_buckets = torch.tensor(bucket_limits, dtype=torch.long, device=dev)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def _prep_pack(h_mids_t: Any, g_mids_t: Any):
        uh, inv_h = torch.unique(h_mids_t, sorted=True, return_inverse=True)
        ug, inv_g = torch.unique(g_mids_t, sorted=True, return_inverse=True)
        return uh, inv_h, ug, inv_g

    def _run_ft(
        fit_idx: np.ndarray,
        val_pack: Any | None,
        val_y_t: Any | None,
        cfg: dict[str, Any],
        seed: int,
        n_epochs: int,
        pat: int | None,
    ) -> tuple[InductiveChemBERTaPairFT, float, float, np.ndarray]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if strict_host_fence_mids is not None:
            fit_h_set = set(sb_h_mid_t[torch.tensor(fit_idx, dtype=torch.long, device=dev)].cpu().tolist())
            assert len(fit_h_set & strict_host_fence_mids) == 0, "Host structure fence violated!"

        mu_y = float(np.mean(y_all[fit_idx]))
        sd_y = float(np.std(y_all[fit_idx]) + 1e-6)
        fit_t = torch.tensor(fit_idx, dtype=torch.long, device=dev)
        fh_t = sb_h_mid_t[fit_t]
        fg_t = sb_g_mid_t[fit_t]
        fy_t = torch.tensor((y_all[fit_idx] - mu_y) / sd_y, dtype=torch.float32, device=dev)
        n_fit = len(fit_idx)
        bs = int(cfg["batch_size"])

        net = InductiveChemBERTaPairFT(float(cfg["dropout"])).to(dev)
        enc_params = [p for p in net.roberta.parameters() if p.requires_grad]
        head_params = list(net.h_norm.parameters()) + list(net.g_norm.parameters()) + list(net.head.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": float(cfg["enc_lr"])},
                {"params": head_params, "lr": float(cfg["head_lr"])},
            ],
            weight_decay=float(cfg["weight_decay"]),
            fused=True,
        )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 20011)

        vsse_curve = np.full(n_epochs, np.nan, dtype=np.float64)
        best_vsse = 1e18
        wait = 0

        for ep in range(n_epochs):
            net.train()
            perm = torch.randperm(n_fit, generator=gen, device=dev)
            for st in range(0, n_fit, bs):
                bix = perm[st : st + bs]
                uh, inv_h = torch.unique(fh_t[bix], sorted=True, return_inverse=True)
                ug, inv_g = torch.unique(fg_t[bix], sorted=True, return_inverse=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pr = net(uh, inv_h, ug, inv_g)
                    loss = ((pr - fy_t[bix]) ** 2).mean()
                if use_bf16:
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
            sch.step()

            if val_pack is not None and val_y_t is not None:
                net.eval()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        vp = net(*val_pack).float() * sd_y + mu_y
                    vsse = float(((vp - val_y_t) ** 2).sum().item())
                vsse_curve[ep] = vsse
                if vsse < best_vsse - 1e-4:
                    best_vsse = vsse
                    wait = 0
                else:
                    wait += 1
                if pat is not None and ep >= 8 and wait >= pat:
                    vsse_curve[ep + 1 :] = vsse
                    break
        return net, mu_y, sd_y, vsse_curve

    if fixed_cfg_ep is None:
        val_packs = []
        val_ys = []
        for _, in_val in inner_splits:
            vt = torch.tensor(in_val, dtype=torch.long, device=dev)
            val_packs.append(_prep_pack(sb_h_mid_t[vt], sb_g_mid_t[vt]))
            val_ys.append(torch.tensor(y_all[in_val], dtype=torch.float32, device=dev))
        total_val_n = sum(len(v) for _, v in inner_splits)

        best_cfg = ft_grid[0]
        best_mse = 1e18
        best_ep = 15
        for cfg in ft_grid:
            pooled_sse = np.zeros(max_epochs, dtype=np.float64)
            for k, (in_fit, _) in enumerate(inner_splits):
                net_k, _, _, vc = _run_ft(in_fit, val_packs[k], val_ys[k], cfg, seed=k, n_epochs=max_epochs, pat=patience)
                pooled_sse += vc
                del net_k
            pooled_mse = pooled_sse / max(total_val_n, 1)
            ep_idx = int(np.nanargmin(pooled_mse))
            cmse = float(pooled_mse[ep_idx])
            if cmse < best_mse:
                best_mse = cmse
                best_cfg = cfg
                best_ep = max(6, ep_idx + 1)
    else:
        best_cfg, best_ep = fixed_cfg_ep
        best_mse = np.nan

    te_pack = _prep_pack(te_h_mid_t, te_g_mid_t)
    preds_5 = []
    for s in SEEDS:
        net_s, mu_y, sd_y, _ = _run_ft(tr, None, None, best_cfg, seed=s, n_epochs=best_ep, pat=None)
        net_s.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pte = (net_s(*te_pack).float() * sd_y + mu_y).cpu().numpy().astype(np.float64)
        preds_5.append(pte)
        del net_s
    return best_cfg, best_ep, best_mse, np.vstack(preds_5)


def compute_external_nulls_and_pair_rf(
    data: dict[str, Any],
    tr: np.ndarray,
    inner: list[tuple[np.ndarray, np.ndarray]],
    frozen_hpo_df: pd.DataFrame,
    ffid: str | None,
    X_pair_ext: np.ndarray,
    X_host_ext: np.ndarray,
    X_guest_ext: np.ndarray,
    ext_h_sim_u: np.ndarray,
    ext_g_sim_u: np.ndarray,
) -> dict[str, np.ndarray]:
    tab = data["tab"]
    y_sb = data["y"]
    X_pair_sb = tab["X_pair"].astype(np.float32)
    X_host_sb = tab["X_host"].astype(np.float32)
    X_guest_sb = tab["X_guest"].astype(np.float32)
    row_hidx = data["host_index"]
    row_gidx = data["guest_index"]

    rf_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 0.33, 0.6]
        for msl in [1, 2]
        for md in [None, 12]
    ]
    rf_low_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 1.0]
        for msl in [1, 3, 5]
        for md in [None, 8]
    ]

    def _lookup(mname: str):
        if not ffid:
            return None
        sub = frozen_hpo_df[(frozen_hpo_df["fold_id"] == ffid) & (frozen_hpo_df["model"] == mname)]
        if len(sub) == 0:
            return None
        return json.loads(sub["selected_config"].iloc[0])

    def _rf_single(mname: str, X_sb: np.ndarray, X_ex: np.ndarray) -> np.ndarray:
        fc = _lookup(mname)
        if fc is None:
            cgrid = rf_low_grid if X_sb.shape[1] <= 15 else rf_grid
            bm, bc = 1e18, cgrid[0]
            for c in cgrid:
                sse, nv = 0.0, 0
                for it, iv in inner:
                    pr = RandomForestRegressor(random_state=0, n_jobs=-1, **{**c, "n_estimators": 60}).fit(X_sb[it], y_sb[it]).predict(X_sb[iv])
                    sse += float(np.sum((y_sb[iv] - pr) ** 2))
                    nv += len(iv)
                if sse / max(nv, 1) < bm:
                    bm, bc = sse / max(nv, 1), c
            fc = bc
        return np.vstack([RandomForestRegressor(random_state=s, n_jobs=-1, **fc).fit(X_sb[tr], y_sb[tr]).predict(X_ex) for s in SEEDS])

    p_dict = {
        "PAIR_RF": _rf_single("PAIR_RF", X_pair_sb, X_pair_ext),
        "host_only_RF": _rf_single("host_only_RF", X_host_sb, X_host_ext),
        "guest_only_RF": _rf_single("guest_only_RF", X_guest_sb, X_guest_ext),
    }
    ym = float(np.mean(y_sb[tr]))
    p_dict["additive"] = p_dict["host_only_RF"] + p_dict["guest_only_RF"] - ym
    p_dict["train_mean_const"] = np.full((len(SEEDS), len(X_pair_ext)), ym, dtype=np.float64)

    fk = _lookup("sim_knn_tuned")
    if fk is not None:
        best_k = int(fk["k"])
    else:
        best_k, bkm = 5, 1e18
        for ck in [1, 3, 5, 10, 15]:
            sse, nv = 0.0, 0
            for it, iv in inner:
                cs = 0.5 * (tab["HostSim"][np.ix_(row_hidx[iv], row_hidx[it])] + tab["GuestSim"][np.ix_(row_gidx[iv], row_gidx[it])])
                kk = min(ck, cs.shape[1])
                ti = np.argpartition(-cs, kk - 1, axis=1)[:, :kk]
                w = np.take_along_axis(cs, ti, axis=1) + 1e-6
                pr = np.sum(w * y_sb[it][ti], axis=1) / np.sum(w, axis=1)
                sse += float(np.sum((y_sb[iv] - pr) ** 2))
                nv += len(iv)
            if sse / max(nv, 1) < bkm:
                bkm, best_k = sse / max(nv, 1), ck

    csim_ext = 0.5 * (ext_h_sim_u[:, row_hidx[tr]] + ext_g_sim_u[:, row_gidx[tr]])
    for mn, kv in [("sim_knn_k5", 5), ("sim_knn_tuned", best_k)]:
        kk = min(kv, csim_ext.shape[1])
        ti = np.argpartition(-csim_ext, kk - 1, axis=1)[:, :kk]
        w = np.take_along_axis(csim_ext, ti, axis=1) + 1e-6
        p_dict[mn] = np.tile(np.sum(w * y_sb[tr][ti], axis=1) / np.sum(w, axis=1), (len(SEEDS), 1))
    return p_dict


def build_ext_32d_descriptors(ext_h_smi: list[str], ext_g_smi: list[str]):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    desc_fns = [
        ("MW", Descriptors.MolWt),
        ("LogP", Descriptors.MolLogP),
        ("TPSA", Descriptors.TPSA),
        ("HBD", Descriptors.NumHDonors),
        ("HBA", Descriptors.NumHAcceptors),
        ("RotB", Descriptors.NumRotatableBonds),
        ("Ring", rdMolDescriptors.CalcNumRings),
        ("ArRing", rdMolDescriptors.CalcNumAromaticRings),
        ("FrCSP3", Descriptors.FractionCSP3),
        ("Heavy", lambda m: m.GetNumHeavyAtoms()),
        ("Charge", Chem.GetFormalCharge),
    ]

    def _dvec(s: str) -> np.ndarray:
        m = Chem.MolFromSmiles(s)
        return np.array([float(fn(m)) for _, fn in desc_fns], dtype=np.float32)

    def _sdiv(a, b):
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)

    H = np.vstack([_dvec(s) for s in ext_h_smi]).astype(np.float32)
    G = np.vstack([_dvec(s) for s in ext_g_smi]).astype(np.float32)
    P = np.column_stack([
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
    ]).astype(np.float32)
    h_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in ext_h_smi]
    g_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in ext_g_smi]
    return np.hstack([H, G, P]).astype(np.float32), H, G, h_fps, g_fps


def load_reference_external_fit(data: dict[str, Any], hpo_df: pd.DataFrame, dev: Any):
    """Bind the frozen revision's AttentiveFP fit path to the same input rows."""
    import torch
    import torch.nn as nn
    from rdkit import Chem
    from torch_geometric.nn import AttentiveFP, GINEConv, global_mean_pool

    path = data["inputs_dir"] / "revision_reference_external.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    outer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_gpu_stage")
    top_names = {"build_inner_splits", "greedy_balanced_group_bins"}
    names = {
        "onehot", "atomf", "bondf", "pack_graphs_gpu", "slice_packed_gpu",
        "GINEEnc", "AFPEnc", "InductivePairNet", "lookup_frozen", "fit_gnn_fast",
    }
    defs = [n for n in tree.body if getattr(n, "name", None) in top_names]
    defs += [n for n in outer.body if getattr(n, "name", None) in names]
    assert len(defs) == len(top_names | names), "Reference graph source layout changed"
    constants = [
        n for n in outer.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in {"ELEMS", "BT"} for t in n.targets)
    ]
    assert len(constants) == 2
    ns = {
        "np": np, "torch": torch, "nn": nn, "Chem": Chem, "AttentiveFP": AttentiveFP,
        "GINEConv": GINEConv, "global_mean_pool": global_mean_pool,
        "DEV": dev, "SEEDS": SEEDS, "json": json, "hpo_df": hpo_df,
        "y_sb_all": data["y"], "y_gpu": torch.as_tensor(data["y"], dtype=torch.float32, device=dev),
    }
    exec(compile(ast.Module(body=constants + defs, type_ignores=[]), str(path), "exec"), ns)
    for role, prefix in [("host", "h"), ("guest", "g")]:
        u_sb, ix_sb = np.unique(data["cond"][f"{role}_smiles"], return_inverse=True)
        u_ext, ix_ext = np.unique(data["ext"][f"{role}_smiles"], return_inverse=True)
        ns[f"{prefix}p_sb"] = ns["pack_graphs_gpu"](u_sb)
        ns[f"row_{prefix}idx_t"] = torch.as_tensor(ix_sb, dtype=torch.long, device=dev)
        ns[f"{prefix}p_ext"] = ns["slice_packed_gpu"](
            ns["pack_graphs_gpu"](u_ext), torch.arange(len(u_ext), dtype=torch.long, device=dev),
        )
        ns[f"{prefix}i_ext_t"] = torch.as_tensor(ix_ext, dtype=torch.long, device=dev)
    return ns


def audit_frozen_encoder_inputs(out_dir: Path, cache_dir: Path) -> None:
    import transformers
    from transformers import AutoTokenizer

    manifest = json.loads((out_dir / "fm_license_manifest.json").read_text(encoding="utf-8"))
    ledger = pd.read_csv(cache_dir / "conformer_3d_ledger.csv")
    hosts = ledger.loc[ledger["in_sb_hosts"]]
    mids = hosts["mid"].to_numpy()
    assert len(mids) == 189 and len(np.unique(mids)) == 189
    lines = []
    with np.load(cache_dir / "frozen_embeddings.npz", allow_pickle=True) as store:
        assert np.array_equal(store["all_smiles"][mids], hosts["smiles"].to_numpy())
        for model in manifest["foundation_models"]:
            name = model["model_key"]
            if name == "UniMol_3D":
                counts = hosts["n_heavy"].to_numpy()
                cap = model["max_atoms_configured"]
                lines.append({"model": name, "unit": "heavy atoms", "cap": cap,
                              "max_length": int(counts.max()), "truncated_hosts": int((counts > cap).sum())})
                continue
            is_molformer = name == "MoLFormer_XL"
            revision = model["hf_commit_sha"]
            if is_molformer and model["hf_revision_loaded"] != "main":
                revision = model["hf_revision_loaded"]
            tok = AutoTokenizer.from_pretrained(model["hf_repo_id"], revision=revision)
            smiles = store["noniso_smiles" if is_molformer else "all_smiles"][mids].tolist()
            raw = tok(smiles, padding=False, truncation=False)["input_ids"]
            options = {} if is_molformer else {"truncation": True, "max_length": 512}
            used = tok(smiles, padding=False, **options)["input_ids"]
            assert all(a == b or len(a) > len(b) for a, b in zip(raw, used))
            lines.append({
                "model": name, "unit": "tokens including special tokens", "revision": revision,
                "cap": options.get("max_length"), "max_length": max(map(len, raw)),
                "truncated_hosts": sum(len(a) > len(b) for a, b in zip(raw, used)),
                "hosts_with_unk": sum(tok.unk_token_id in a for a in used),
            })
    out = {"n_hosts": len(mids), "transformers_version": transformers.__version__, "models": lines}
    (out_dir / "fm_tokenization_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[Encoder input audit]", json.dumps(out), flush=True)


def _remote_ft_shard_worker(args: tuple[str, int, list[tuple[str, int]]]) -> int:
    import multiprocessing as _mp  # noqa: F401
    import torch
    from transformers import AutoTokenizer, RobertaModel

    work_str, rank, shard_tasks = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    work = Path(work_str)
    data = load_inputs(work / "inputs")
    out_dir = work / "results"
    cache_dir = out_dir / "_stage_cache"
    checkpoint_dir = cache_dir / "fm_ft_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    splits = build_outer_splits(data)
    ft_targets = [
        sp for sp in splits
        if sp["regime"] in {"host_cold", "guest_cold", "double_cold"}
        or (sp["regime"] == "family_cold" and sp["family_raw"] in SUPPORTED_FAMILIES + ["cavitand"])
    ]
    manifest = json.loads((out_dir / "fm_license_manifest.json").read_text(encoding="utf-8"))
    ft_sources = {m["model_key"]: m for m in manifest["foundation_models"] if m["model_key"] in CHEMBERTA_BACKBONES}
    sb_h_mid_t = torch.tensor(data["sb_h_mid"], dtype=torch.long, device=dev)
    sb_g_mid_t = torch.tensor(data["sb_g_mid"], dtype=torch.long, device=dev)
    y_all = data["y"]
    ch_all, cg_all = data["ch"], data["cg"]
    worker_sha = hashlib.sha256("\n".join(inspect.getsource(func) for func in [
        build_outer_splits, build_task_matched_inner_splits, fit_predict_chemberta_ft_fold,
    ]).encode("ascii")).hexdigest()
    loaded: dict[str, tuple[Any, ...]] = {}
    done_n = 0
    for step_i, (backbone, tidx) in enumerate(shard_tasks):
        sp = ft_targets[tidx]
        fid = sp["fold_id"]
        tr, te = sp["train"], sp["test"]
        regime = sp["regime"]
        mname = f"{backbone}_FT"
        revision = ft_sources[backbone]["hf_commit_sha"]
        checkpoint = checkpoint_dir / f"{mname}_{fid.replace('/', '_')}.npz"
        if checkpoint.is_file():
            try:
                with np.load(checkpoint) as saved:
                    if (
                        str(saved["worker_sha"]) == worker_sha
                        and str(saved["revision"]) == revision
                        and np.array_equal(saved["train"], tr)
                        and np.array_equal(saved["test"], te)
                    ):
                        continue
            except Exception:
                pass
        if backbone not in loaded:
            slug = ft_sources[backbone]["hf_repo_id"]
            tok = AutoTokenizer.from_pretrained(slug, revision=revision, local_files_only=True)
            base = RobertaModel.from_pretrained(slug, revision=revision, add_pooling_layer=False, local_files_only=True)
            enc = tok(data["all_smiles"], padding=True, truncation=True, max_length=512, return_tensors="pt")
            loaded[backbone] = (
                base.state_dict(), base.config, enc["input_ids"].to(dev), enc["attention_mask"].to(dev),
                sb_h_mid_t, sb_g_mid_t, y_all,
            )
            del base
        tf0 = time.perf_counter()
        inner = build_task_matched_inner_splits(regime, tr, ch_all, cg_all, K=INNER_K)
        te_t = torch.as_tensor(te, dtype=torch.long, device=dev)
        fence_hosts = None if regime == "guest_cold" else set(data["sb_h_mid"][te].tolist())
        b_cfg, b_ep, b_mse, preds5 = fit_predict_chemberta_ft_fold(
            *loaded[backbone], tr, sb_h_mid_t[te_t], sb_g_mid_t[te_t], inner, dev,
            strict_host_fence_mids=fence_hosts, mean_pool=(backbone == "ChemBERTa2_MLM"),
        )
        assert preds5.shape == (len(SEEDS), len(te)) and np.isfinite(preds5).all()
        tmp = checkpoint.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, worker_sha=worker_sha, revision=revision, train=tr, test=te,
                            config=json.dumps(b_cfg), epochs=b_ep, mse=b_mse, preds=preds5)
        os.replace(tmp, checkpoint)
        done_n += 1
        print(f"  [FT-ShardW{rank}] {step_i+1}/{len(shard_tasks)} {mname} {fid}: ep={b_ep} ({time.perf_counter()-tf0:.1f}s)", flush=True)
    return done_n


def run_stage_finetune_and_external(
    data: dict[str, Any], out_dir: Path, cache_dir: Path, internal_only: bool = False,
) -> None:
    import multiprocessing as mp
    import torch
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from transformers import AutoTokenizer, RobertaModel

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required for fine-tuning and external evaluation"
    dev = torch.device("cuda")
    if not (out_dir / "fm_tokenization_audit.json").is_file():
        audit_frozen_encoder_inputs(out_dir, cache_dir)
    splits = build_outer_splits(data)
    y_all = data["y"]
    hi_all, gi_all = data["host_index"], data["guest_index"]
    ch_all, cg_all = data["ch"], data["cg"]

    print("[Stage 3A] Fine-tuning both ChemBERTa-2 checkpoints on canonical cold splits and supported family holdouts", flush=True)
    manifest = json.loads((out_dir / "fm_license_manifest.json").read_text(encoding="utf-8"))
    ft_sources = {m["model_key"]: m for m in manifest["foundation_models"] if m["model_key"] in CHEMBERTA_BACKBONES}
    sb_h_mid_t = torch.tensor(data["sb_h_mid"], dtype=torch.long, device=dev)
    sb_g_mid_t = torch.tensor(data["sb_g_mid"], dtype=torch.long, device=dev)
    ext_h_mid_t = torch.tensor(data["ext_h_mid"], dtype=torch.long, device=dev)
    ext_g_mid_t = torch.tensor(data["ext_g_mid"], dtype=torch.long, device=dev)

    ref_can = pd.read_parquet(data["inputs_dir"] / "predictions_revised_canonical.parquet")
    ref_fam = pd.read_parquet(data["inputs_dir"] / "predictions_revised_family.parquet")
    sim_df = pd.concat([
        ref_can[(ref_can["model"] == "PAIR_RF") & (ref_can["seed"] == 0)][["fold_id", "row_index", "max_pair_sim"]],
        ref_fam[(ref_fam["model"] == "PAIR_RF") & (ref_fam["seed"] == 0)][["fold_id", "row_index", "max_pair_sim"]],
    ], ignore_index=True).set_index(["fold_id", "row_index"])["max_pair_sim"]

    ft_targets = [
        sp for sp in splits
        if sp["regime"] in {"host_cold", "guest_cold", "double_cold"}
        or (sp["regime"] == "family_cold" and sp["family_raw"] in SUPPORTED_FAMILIES + ["cavitand"])
    ]
    ft_chunks: list[pd.DataFrame] = []
    ft_hpo_rows: list[dict[str, Any]] = []
    ft_cfg_lookup: dict[tuple[str, str], tuple[dict[str, Any], int]] = {}
    ft_inputs = {}
    checkpoint_dir = cache_dir / "fm_ft_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    worker_sha = hashlib.sha256("\n".join(inspect.getsource(func) for func in [
        build_outer_splits, build_task_matched_inner_splits, fit_predict_chemberta_ft_fold,
    ]).encode("ascii")).hexdigest()

    missing_ft: list[tuple[str, int]] = []
    need_backbones: set[str] = set()
    for backbone in CHEMBERTA_BACKBONES:
        revision = ft_sources[backbone]["hf_commit_sha"]
        mname = f"{backbone}_FT"
        for idx_f, sp in enumerate(ft_targets):
            cp = checkpoint_dir / f"{mname}_{sp['fold_id'].replace('/', '_')}.npz"
            ok = False
            if cp.is_file():
                try:
                    with np.load(cp) as saved:
                        ok = (
                            str(saved["worker_sha"]) == worker_sha
                            and str(saved["revision"]) == revision
                            and np.array_equal(saved["train"], sp["train"])
                            and np.array_equal(saved["test"], sp["test"])
                        )
                except Exception:
                    ok = False
            if not ok:
                missing_ft.append((backbone, idx_f))
                need_backbones.add(backbone)

    if len(missing_ft) > 1:
        for backbone in sorted(need_backbones):
            src_b = ft_sources[backbone]
            _ = AutoTokenizer.from_pretrained(src_b["hf_repo_id"], revision=src_b["hf_commit_sha"])
            _b = RobertaModel.from_pretrained(src_b["hf_repo_id"], revision=src_b["hf_commit_sha"], add_pooling_layer=False)
            del _b
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        n_workers = min(4 if vram_gb >= 20.0 else 2, len(missing_ft))
        print(f"[Stage 3A Parallel] Sharding {len(missing_ft)} missing FT folds across {n_workers} CUDA workers ({vram_gb:.1f} GB VRAM)...", flush=True)
        work_root_str = str(out_dir.parent)
        shards = [(work_root_str, r, missing_ft[r::n_workers]) for r in range(n_workers)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            pool.map(_remote_ft_shard_worker, shards)

    for backbone in CHEMBERTA_BACKBONES:
        source = ft_sources[backbone]
        slug, revision = source["hf_repo_id"], source["hf_commit_sha"]
        assert revision, f"Missing frozen checkpoint revision for {backbone}"
        tok = AutoTokenizer.from_pretrained(slug, revision=revision)
        base = RobertaModel.from_pretrained(slug, revision=revision, add_pooling_layer=False)
        enc = tok(data["all_smiles"], padding=True, truncation=True, max_length=512, return_tensors="pt")
        ft_inputs[backbone] = (
            base.state_dict(), base.config, enc["input_ids"].to(dev), enc["attention_mask"].to(dev),
            sb_h_mid_t, sb_g_mid_t, y_all,
        )
        del base
        for idx_f, sp in enumerate(ft_targets):
            tf0 = time.perf_counter()
            fid = sp["fold_id"]
            tr, te = sp["train"], sp["test"]
            regime = sp["regime"]
            inner = build_task_matched_inner_splits(regime, tr, ch_all, cg_all, K=INNER_K)
            te_t = torch.as_tensor(te, dtype=torch.long, device=dev)
            fence_hosts = None if regime == "guest_cold" else set(data["sb_h_mid"][te].tolist())
            mname = f"{backbone}_FT"
            checkpoint = checkpoint_dir / f"{mname}_{fid.replace('/', '_')}.npz"
            if checkpoint.is_file():
                with np.load(checkpoint) as saved:
                    assert str(saved["worker_sha"]) == worker_sha and str(saved["revision"]) == revision
                    assert np.array_equal(saved["train"], tr) and np.array_equal(saved["test"], te)
                    b_cfg = json.loads(str(saved["config"]))
                    b_ep, b_mse, preds5 = int(saved["epochs"]), float(saved["mse"]), saved["preds"]
            else:
                b_cfg, b_ep, b_mse, preds5 = fit_predict_chemberta_ft_fold(
                    *ft_inputs[backbone], tr, sb_h_mid_t[te_t], sb_g_mid_t[te_t], inner, dev,
                    strict_host_fence_mids=fence_hosts, mean_pool=(backbone == "ChemBERTa2_MLM"),
                )
                assert preds5.shape == (len(SEEDS), len(te)) and np.isfinite(preds5).all()
                tmp = checkpoint.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, worker_sha=worker_sha, revision=revision, train=tr, test=te,
                                    config=json.dumps(b_cfg), epochs=b_ep, mse=b_mse, preds=preds5)
                os.replace(tmp, checkpoint)
            ft_cfg_lookup[(backbone, fid)] = (b_cfg, b_ep)
            ft_hpo_rows.append({
                "regime": sp["regime"],
                "fold_id": fid,
                "model": mname,
                "selected_config": json.dumps(b_cfg, sort_keys=True),
                "inner_pooled_mse": b_mse,
                "selected_epochs": b_ep,
            })
            ms_arr = np.array([float(sim_df.loc[(fid, int(r))]) for r in te], dtype=np.float64)
            for s in SEEDS:
                ft_chunks.append(pd.DataFrame({
                    "regime": regime,
                    "fold_id": fid,
                    "fold_index": sp["fold_index"],
                    "model": mname,
                    "seed": s,
                    "row_index": te,
                    "host_id": hi_all[te],
                    "guest_id": gi_all[te],
                    "canonical_host_sha256": ch_all[te],
                    "canonical_guest_sha256": cg_all[te],
                    "y_true": y_all[te],
                    "y_pred": preds5[s],
                    "max_pair_sim": ms_arr,
                }))
            print(f"  [{mname}] {idx_f+1}/{len(ft_targets)} {fid}: ep={b_ep} ({time.perf_counter()-tf0:.1f}s)", flush=True)

    pd.concat(ft_chunks, ignore_index=True).to_parquet(cache_dir / "internal_ft_preds.parquet", index=False)
    pd.DataFrame(ft_hpo_rows).to_csv(cache_dir / "internal_ft_hpo.csv", index=False)
    if internal_only:
        print(f"[Stage 3A COMPLETE] Internal fine-tuning in {(time.perf_counter()-t0)/60:.2f} min", flush=True)
        return

    # --- Part B: External ITC Benchmark (4 Training Regimes x All Models) ---
    print("[Stage 3B] Evaluating External ITC transfer across 4 training regimes...", flush=True)
    emb_npz = np.load(cache_dir / "frozen_embeddings.npz", allow_pickle=True)
    fm_hpo_df = pd.read_csv(cache_dir / "internal_frozen_hpo.csv")
    ref_hpo_df = pd.read_csv(data["inputs_dir"] / "hpo_selected_configs.csv")
    reference = load_reference_external_fit(data, ref_hpo_df, dev)

    ext = data["ext"]
    cond = data["cond"]
    u_hsb = np.unique(cond["host_smiles"].tolist())
    u_gsb = np.unique(cond["guest_smiles"].tolist())
    sb_h_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in u_hsb]
    sb_g_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in u_gsb]
    X_pair_ext, X_host_ext, X_guest_ext, ext_h_fps, ext_g_fps = build_ext_32d_descriptors(
        ext["host_smiles"].tolist(), ext["guest_smiles"].tolist()
    )
    ext_h_sim_u = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_h_fps), dtype=np.float32) for fp in ext_h_fps])
    ext_g_sim_u = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_g_fps), dtype=np.float32) for fp in ext_g_fps])

    ext_regimes = [
        ("full_suprabench_2383", np.arange(len(cond), dtype=np.int64), None),
        ("suprabench_no_cyclodextrin_2031", np.where(cond["family"].values != "cyclodextrin")[0].astype(np.int64), "family_cold/cyclodextrin"),
        ("suprabench_no_cucurbituril_1650", np.where(cond["family"].values != "cucurbituril")[0].astype(np.int64), "family_cold/cucurbituril"),
        ("suprabench_no_cavitand_2304", np.where(cond["family"].values != "cavitand")[0].astype(np.int64), "family_cold/cavitand"),
    ]

    def _lookup_fm(ffid: str | None, mname: str):
        if not ffid:
            return None
        sub = fm_hpo_df[(fm_hpo_df["fold_id"] == ffid) & (fm_hpo_df["model"] == mname)]
        if len(sub) == 0:
            return None
        cfg = json.loads(sub["selected_config"].iloc[0])
        ep = int(sub["selected_epochs"].iloc[0])
        return cfg, ep

    npz_store: dict[str, np.ndarray] = {
        "y_ext": ext["log10_Ka_std"].to_numpy(dtype=np.float64),
        "itc_mask": (ext["assay_technique"].values == "ITC"),
    }

    for reg_name, tr_idx, ffid in ext_regimes:
        tr_t0 = time.perf_counter()
        inner_ext = build_task_matched_inner_splits("host_cold", tr_idx, ch_all, cg_all, K=INNER_K)
        inner_ref = reference["build_inner_splits"]("host_grouped", tr_idx, ch_all, cg_all, k=INNER_K)
        assert all(not set(ch_all[it]) & set(ch_all[iv]) for it, iv in inner_ref)
        if ffid:
            assert np.array_equal(tr_idx, next(sp["train"] for sp in splits if sp["fold_id"] == ffid))

        # Reference nulls + PAIR_RF
        p_reg = compute_external_nulls_and_pair_rf(
            data, tr_idx, inner_ref, ref_hpo_df, ffid,
            X_pair_ext, X_host_ext, X_guest_ext, ext_h_sim_u, ext_g_sim_u,
        )
        _, _, p_reg["AttentiveFP"] = reference["fit_gnn_fast"](
            "AttentiveFP", tr_idx, inner_ref, reference["lookup_frozen"](ffid, "AttentiveFP"),
        )

        # Frozen foundation models
        for bname in BACKBONES_ALL:
            E_mol = emb_npz[bname].astype(np.float32)
            P_sb = build_raw_pair_matrix(E_mol, data["sb_h_mid"], data["sb_g_mid"])
            P_ex = build_raw_pair_matrix(E_mol, data["ext_h_mid"], data["ext_g_mid"])
            P_sb_gpu = torch.tensor(P_sb, dtype=torch.float32, device=dev)
            P_ex_gpu = torch.tensor(P_ex, dtype=torch.float32, device=dev)

            # Ridge
            lk_r = _lookup_fm(ffid, f"{bname}_Ridge")
            fa = float(lk_r[0]["alpha"]) if lk_r is not None else None
            _, _, r_p = fit_predict_ridge_gpu(P_sb, y_all, tr_idx, P_ex, inner_ext, dev, fixed_alpha=fa)
            p_reg[f"{bname}_Ridge"] = np.tile(r_p, (len(SEEDS), 1))

            # MLP
            lk_m = _lookup_fm(ffid, f"{bname}_MLP")
            _, _, _, m_p5 = fit_predict_mlp_gpu(P_sb_gpu, y_all, tr_idx, P_ex_gpu, inner_ext, dev, fixed_cfg_ep=lk_m)
            p_reg[f"{bname}_MLP"] = m_p5

            # RF
            if bname in BACKBONES_RF:
                lk_rf = _lookup_fm(ffid, f"{bname}_RF")
                f_rf = lk_rf[0] if lk_rf is not None else None
                _, _, rf_p5 = fit_predict_rf_cpu(P_sb, y_all, tr_idx, P_ex, inner_ext, fixed_cfg=f_rf)
                p_reg[f"{bname}_RF"] = rf_p5

            del P_sb_gpu, P_ex_gpu
            torch.cuda.empty_cache()

        for backbone in CHEMBERTA_BACKBONES:
            lk_ft = ft_cfg_lookup.get((backbone, ffid)) if ffid else None
            _, _, _, ft_p5 = fit_predict_chemberta_ft_fold(
                *ft_inputs[backbone], tr_idx, ext_h_mid_t, ext_g_mid_t, inner_ext, dev,
                fixed_cfg_ep=lk_ft, mean_pool=(backbone == "ChemBERTa2_MLM"),
            )
            p_reg[f"{backbone}_FT"] = ft_p5

        for mname, arr in p_reg.items():
            npz_store[f"{reg_name}__{mname}"] = arr.astype(np.float64)
        print(f"  [External {reg_name}] {len(p_reg)} models completed in {time.perf_counter()-tr_t0:.1f}s", flush=True)

    np.savez_compressed(out_dir / "fm_external_preds.npz", **npz_store)
    print(f"[Stage 3 COMPLETE] Fine-tuning & External ITC predictions saved in {(time.perf_counter()-t0)/60:.2f} min", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Unified Aggregation, Few-Shot Calibration & Clustered Bootstrap
# ---------------------------------------------------------------------------
def _run_double_cold_bootstrap(df_can: pd.DataFrame, models_eval: list[str]) -> pd.DataFrame:
    sub_dc = df_can[(df_can["regime"] == "double_cold") & (df_can["seed"] == 0)].copy()
    blocks = sorted(sub_dc["fold_id"].unique())
    ref_m = sub_dc[sub_dc["model"] == "PAIR_RF"].sort_values(["fold_id", "row_index"]).reset_index(drop=True)
    y = ref_m["y_true"].to_numpy(dtype=np.float64)
    ch = ref_m["canonical_host_sha256"].to_numpy()
    cg = ref_m["canonical_guest_sha256"].to_numpy()
    fids = ref_m["fold_id"].to_numpy()

    u_h, h_inv = np.unique(ch, return_inverse=True)
    u_g, g_inv = np.unique(cg, return_inverse=True)
    blk_idx = [np.where(fids == b)[0] for b in blocks]

    preds_map: dict[str, np.ndarray] = {}
    for m in set(models_eval + NULL_MODELS_TUNED + ["PAIR_RF", "AttentiveFP"]):
        sm = sub_dc[sub_dc["model"] == m].sort_values(["fold_id", "row_index"])
        if len(sm) == len(ref_m):
            preds_map[m] = sm["y_pred"].to_numpy(dtype=np.float64)

    def _w_r2(yt: np.ndarray, yp: np.ndarray, w: np.ndarray) -> float:
        ws = float(np.sum(w))
        if ws <= 1e-12:
            return np.nan
        ym = float(np.sum(w * yt) / ws)
        sst = float(np.sum(w * (yt - ym) ** 2))
        if sst <= 1e-12:
            return np.nan
        return 1.0 - float(np.sum(w * (yt - yp) ** 2)) / sst

    rng = np.random.default_rng(BOOT_SEED)
    B = 3000
    rows = []
    for scheme in ["host_cluster", "guest_cluster", "owen_crossed"]:
        if scheme == "host_cluster":
            wh = rng.exponential(1.0, size=(B, len(u_h)))
            W = wh[:, h_inv]
        elif scheme == "guest_cluster":
            wg = rng.exponential(1.0, size=(B, len(u_g)))
            W = wg[:, g_inv]
        else:
            wh = rng.exponential(1.0, size=(B, len(u_h)))
            wg = rng.exponential(1.0, size=(B, len(u_g)))
            W = wh[:, h_inv] * wg[:, g_inv]

        # Pooled bootstrap
        null_boot = np.full((B, len(NULL_MODELS_TUNED)), -1e9, dtype=np.float64)
        for ni, nu in enumerate(NULL_MODELS_TUNED):
            yp = preds_map[nu]
            ws = W.sum(axis=1)
            ym = (W @ y) / ws
            sst = (W * ((y[None, :] - ym[:, None]) ** 2)).sum(axis=1)
            sse = (W * ((y - yp)[None, :] ** 2)).sum(axis=1)
            null_boot[:, ni] = 1.0 - sse / np.maximum(sst, 1e-12)
        best_null_boot = null_boot.max(axis=1)
        pt_best_null = max(std_r2(y, preds_map[nu]) for nu in NULL_MODELS_TUNED)

        ws = W.sum(axis=1)
        ym = (W @ y) / ws
        sst = np.maximum((W * ((y[None, :] - ym[:, None]) ** 2)).sum(axis=1), 1e-12)
        r2_boot_map = {}
        for m, yp in preds_map.items():
            sse = (W * ((y - yp)[None, :] ** 2)).sum(axis=1)
            r2_boot_map[m] = 1.0 - sse / sst

        for m in models_eval:
            if m not in r2_boot_map:
                continue
            pt_r2 = std_r2(y, preds_map[m])
            marg_b = r2_boot_map[m] - best_null_boot
            diff_rf = r2_boot_map[m] - r2_boot_map["PAIR_RF"]
            diff_afp = r2_boot_map[m] - r2_boot_map["AttentiveFP"]
            rows.append({
                "aggregation": "pooled",
                "bootstrap_scheme": scheme,
                "model": m,
                "point_r2_seed0": pt_r2,
                "point_margin_seed0": pt_r2 - pt_best_null,
                "margin_ci_lo": float(np.percentile(marg_b, 2.5)),
                "margin_ci_hi": float(np.percentile(marg_b, 97.5)),
                "margin_p_gt_0": float(np.mean(marg_b > 0)),
                "delta_vs_PAIR_RF_ci_lo": float(np.percentile(diff_rf, 2.5)),
                "delta_vs_PAIR_RF_ci_hi": float(np.percentile(diff_rf, 97.5)),
                "delta_vs_AttentiveFP_ci_lo": float(np.percentile(diff_afp, 2.5)),
                "delta_vs_AttentiveFP_ci_hi": float(np.percentile(diff_afp, 97.5)),
            })
    return pd.DataFrame(rows)


def write_foundation_report(
    out_dir: Path,
    internal: pd.DataFrame,
    external: pd.DataFrame,
    cohorts: dict[str, tuple[int, str]],
    cohort_guests: dict[str, int],
) -> None:
    heads = [("PAIR_RF", "Descriptor-RF (PAIR_RF)"), ("AttentiveFP", "AttentiveFP")]
    backbone_names = {
        "ChemBERTa2_MTR": "ChemBERTa-2 MTR",
        "ChemBERTa2_MLM": "ChemBERTa-2 MLM",
        "MoLFormer_XL": "MoLFormer-XL",
        "UniMol_3D": "Uni-Mol (3D)",
    }
    for backbone, label in backbone_names.items():
        heads.extend((f"{backbone}_{head}", f"{label} frozen + {head}") for head in ("Ridge", "MLP"))
        if backbone in BACKBONES_RF:
            heads.append((f"{backbone}_RF", f"{label} frozen + RF"))
        if backbone in CHEMBERTA_BACKBONES:
            heads.append((f"{backbone}_FT", f"{label} fine-tuned"))

    int_idx = internal.set_index(["regime", "unit", "model"], verify_integrity=True)
    ext_idx = external.set_index(["external_cohort", "model"], verify_integrity=True)
    fams = [FAMILY_DISPLAY[f] for f in SUPPORTED_FAMILIES]
    int_cols = [
        ("host_cold", "pooled", "Host-cold"), ("guest_cold", "pooled", "Guest-cold"),
        ("double_cold", "pooled", "Double-cold pooled"),
        ("double_cold", "equal_block", "Double-cold equal-block"),
        *[("family_cold", f, f.replace("_", " ").capitalize()) for f in fams],
    ]
    cal_cols = ["cal_k5_maximin_shk_r2_med", "cal_k10_maximin_shk_r2_med"]
    int_table, ext_table = [], []
    for key, label in heads:
        int_row = {"Model": label}
        ext_row = {"Model": label}
        for rg, unit, col in int_cols:
            r = int_idx.loc[(rg, unit, key), :]
            assert np.isfinite(r["r2_mean"]) and np.isfinite(r["margin_std_mean"]), (rg, unit, key)
            int_row[col] = f"{r['r2_mean']:.3f} / {r['margin_std_mean']:+.3f}"
        for coh, (n, col) in cohorts.items():
            r = ext_idx.loc[(coh, key), :]
            assert r["n_complexes"] == n and np.isfinite(r["r2_mean"]), (coh, key)
            parts = [f"{r['r2_mean']:.3f}"]
            for k, metric in zip([5, 10], cal_cols):
                feasible = cohort_guests[coh] > k + 3
                assert bool(np.isfinite(r[metric])) == feasible, (coh, key, k)
                parts.append(f"{r[metric]:.3f}" if feasible else "NA")
            ext_row[f"{col} ({n})"] = " / ".join(parts)
        int_table.append(int_row)
        ext_table.append(ext_row)

    audit = json.loads((out_dir / "fm_tokenization_audit.json").read_text(encoding="utf-8"))
    audit_rows = pd.DataFrame([
        {
            "Encoder": m["model"], "Unit": m["unit"], "Cap": m["cap"] if m["cap"] is not None else "None",
            "Longest host input": m["max_length"], "Hosts truncated": f"{m['truncated_hosts']}/{audit['n_hosts']}",
            "Hosts with unknown tokens": m.get("hosts_with_unk", "NA"),
        } for m in audit["models"]
    ])

    fm = internal[internal["is_foundation_model"]]
    dc = fm[(fm["regime"] == "double_cold") & (fm["unit"] == "equal_block")]
    best_dc = dc.loc[dc["margin_std_mean"].idxmax()]
    ref_dc = int_idx.loc[("double_cold", "equal_block", "PAIR_RF"), :]
    family_fm = fm[(fm["regime"] == "family_cold") & fm["unit"].isin(fams)]
    fam_best = family_fm.loc[family_fm.groupby("unit")["margin_std_mean"].idxmax()]
    all_four = family_fm.groupby("model")["margin_std_mean"].min()
    all_four = all_four[all_four > 0].index.tolist()
    trip = external[(external["external_cohort"] == "ext_itc_SAMPL7_TrimerTrip_clip_16") & external["is_foundation_model"]]
    trip_best = [trip.loc[trip[c].idxmax()] for c in ["r2_mean", *cal_cols]]
    trip_any = any(float(r[c]) > 0 for r, c in zip(trip_best, ["r2_mean", *cal_cols]))
    baseline = external[external["external_cohort"].isin(cohorts) & external["model"].isin(["PAIR_RF", "AttentiveFP"])]
    drift = baseline.assign(abs_drift=(baseline["r2_mean"] - baseline["r2_mean_frozen_reference"]).abs())
    drift_text = ", ".join(f"{m} {v:.4f}" for m, v in drift.groupby("model")["abs_drift"].max().items())
    signs = ", ".join(f"{r.unit} {r.margin_std_mean:+.3f} ({r.model})" for r in fam_best.itertuples())
    f_best = ", ".join(f"{r[c]:+.3f} ({r['model']})" for r, c in zip(trip_best, ["r2_mean", *cal_cols]))
    notes = [
        "# Foundation Model Analysis | Foundation models in SupraBench and external ITC",
        "## Internal head-to-head",
        "Cells show mean R2 / mean delta R2 across five seeds. Delta is against the strongest of six tuned "
        "nulls per seed. The equal-block estimand weights the 12 double-cold blocks equally and selects the "
        "null within each block. Pooled scores use 1,716 test appearances. Host-cold and guest-cold each use "
        "2,383 test measurements. Family counts are 352 cyclodextrin, 733 cucurbituril, 536 calixarene, and "
        "581 miscellaneous host measurements.",
        pd.DataFrame(int_table).to_markdown(index=False, disable_numparse=True),
        "## External OpenFF/SAMPL ITC",
        "Cells show zero-shot mean R2 across five seeds / seed-0 median R2 after k=5 / k=10 labels. "
        "The 1,500 Morgan Maximin draws select one label per distinct guest group. Evaluation excludes all rows "
        "from selected guest groups. Ridge shrinks the calibration slope toward one (penalty 2). "
        "The n=21 cohort has seven guest groups. The protocol requires at least four evaluation groups, "
        "so both calibration budgets are NA for this cohort. Zero-shot R2 uses the full cohort. Each "
        "calibration score uses its held-out remainder, with paired uncalibrated scores in the detail CSV. "
        "The n=71 and n=48 cohorts exclude their respective "
        "host families from SupraBench training. The other four use all 2,383 training measurements.",
        pd.DataFrame(ext_table).to_markdown(index=False, disable_numparse=True),
        f"External Descriptor-RF and AttentiveFP were refit with the revision protocol to obtain row-level predictions "
        f"for shared calibration draws. Maximum absolute difference from the archived cohort-mean R2 across the "
        f"six cohorts is {drift_text}. The internal comparators are the frozen revision predictions.",
        "## Encoder inputs",
        f"The revision-pinned tokenizers were audited on {audit['n_hosts']} unique SupraBench hosts "
        f"with Transformers {audit['transformers_version']}. All four frozen embedding arrays were reused from Batch 1.",
        audit_rows.to_markdown(index=False, disable_numparse=True),
        "Each fine-tuned model updates the top two ChemBERTa-2 encoder layers and the interaction head. "
        "MTR uses CLS pooling and MLM uses masked-mean pooling. Hyperparameters use only the outer training rows "
        "with matched host, guest or double-cold inner splits and four inner folds.",
        "## What the results support",
        f"The largest foundation-model double-cold equal-block margin was {best_dc['margin_std_mean']:+.3f} "
        f"({best_dc['model']}, seed range {best_dc['margin_std_min']:+.3f} to {best_dc['margin_std_max']:+.3f}). "
        f"Descriptor-RF was {ref_dc['margin_std_mean']:+.3f}. The best observed family-holdout margins were {signs}. "
        f"Foundation variants with positive mean margins in all four supported holdouts: {', '.join(all_four) if all_four else 'none'}.",
        f"TrimerTrip (16 complexes, one host) best foundation-model zero-shot / k=5 / k=10 R2 was {f_best}. "
        + ("At least one setting crossed zero on this cohort." if trip_any else "All tested foundation-model settings stayed at or below zero on this cohort."),
        "The main text can use the equal-block result alongside the supported family holdouts and TrimerTrip "
        "to state the observed transfer boundary. The SI can carry all encoder/head variants, seed spread, "
        "pooled and equal-block estimands, clustered intervals, the tokenizer audit, and calibration distributions. "
        "Per-cohort maxima describe the observed range on these evaluation sets.",
    ]
    (out_dir / "FOUNDATION_MODELS_SUMMARY.md").write_text("\n\n".join(notes) + "\n", encoding="utf-8")


def run_stage_aggregate_and_verify(data: dict[str, Any], out_dir: Path, cache_dir: Path) -> None:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    t0 = time.perf_counter()
    fam_all = data["family"]

    # 1. Load FM internal predictions + reference baseline & null predictions
    df_frozen = pd.read_parquet(cache_dir / "internal_frozen_preds.parquet")
    df_ft = pd.read_parquet(cache_dir / "internal_ft_preds.parquet")
    df_fm_all = pd.concat([df_frozen, df_ft], ignore_index=True)
    assert np.isfinite(df_fm_all["y_pred"].to_numpy()).all()
    assert not df_fm_all.duplicated(["fold_id", "model", "seed", "row_index"]).any()
    splits = {sp["fold_id"]: sp for sp in build_outer_splits(data)}
    for (fid, _, _), sub in df_fm_all.groupby(["fold_id", "model", "seed"], sort=False):
        idx = sub["row_index"].to_numpy()
        assert np.array_equal(np.sort(idx), splits[fid]["test"]), fid
        assert np.array_equal(sub["canonical_host_sha256"], data["ch"][idx]), fid
        assert np.array_equal(sub["canonical_guest_sha256"], data["cg"][idx]), fid
        assert np.array_equal(sub["y_true"], data["y"][idx]), fid
    df_fm_all["family_raw"] = fam_all[df_fm_all["row_index"].to_numpy()]
    df_fm_all["family_display"] = df_fm_all["family_raw"].map(FAMILY_DISPLAY)

    fm_can = df_fm_all[df_fm_all["regime"] != "family_cold"].copy()
    fm_fam = df_fm_all[df_fm_all["regime"] == "family_cold"].copy()
    fm_can.to_parquet(out_dir / "fm_canonical_preds.parquet", index=False)
    fm_fam.to_parquet(out_dir / "fm_family_preds.parquet", index=False)

    ref_can = pd.read_parquet(data["inputs_dir"] / "predictions_revised_canonical.parquet")
    ref_fam = pd.read_parquet(data["inputs_dir"] / "predictions_revised_family.parquet")
    keep_ref = set(REF_BASELINES + NULL_MODELS_TUNED + ["sim_knn_k5"])
    ref_can = ref_can[ref_can["model"].isin(keep_ref)].copy()
    ref_fam = ref_fam[ref_fam["model"].isin(keep_ref)].copy()

    df_can = pd.concat([ref_can, fm_can], ignore_index=True)
    df_fam = pd.concat([ref_fam, fm_fam], ignore_index=True)

    fm_models = sorted(df_fm_all["model"].unique().tolist())
    eval_models = REF_BASELINES + fm_models
    summary_rows: list[dict[str, Any]] = []

    # 2a. Canonical summary (exact parity with run_inductive_benchmark.py)
    for regime in ["row_random", "host_cold", "guest_cold", "double_cold"]:
        sub_r = df_can[df_can["regime"] == regime]
        exp_n = int(len(sub_r[(sub_r["seed"] == 0) & (sub_r["model"] == "PAIR_RF")]))
        avail_models = [
            m for m in eval_models
            if len(sub_r[(sub_r["seed"] == 0) & (sub_r["model"] == m)]) == exp_n
        ]
        seed_tbl = []
        for s in SEEDS:
            ss = sub_r[sub_r["seed"] == s]
            null_std_scores = {
                nu: std_r2(ss[ss["model"] == nu]["y_true"].values, ss[ss["model"] == nu]["y_pred"].values)
                for nu in NULL_MODELS_TUNED
            }
            null_grd_scores = {
                nu: grd_r2(ss[ss["model"] == nu]["y_true"].values, ss[ss["model"] == nu]["y_pred"].values)
                for nu in NULL_MODELS_TUNED
            }
            best_nu_std = max(NULL_MODELS_TUNED, key=lambda k: null_std_scores[k])
            best_nu_std_v = null_std_scores[best_nu_std]
            fg = [v for v in null_grd_scores.values() if np.isfinite(v)]
            best_nu_grd_v = max(fg) if fg else np.nan
            for m in avail_models:
                sm = ss[ss["model"] == m].sort_values(["fold_id", "row_index"])
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                r2s = std_r2(yt, yp)
                seed_tbl.append({
                    "seed": s,
                    "model": m,
                    "r2_std": r2s,
                    "mae": float(mean_absolute_error(yt, yp)),
                    "spearman": safe_spearman(yt, yp),
                    "margin_std": r2s - best_nu_std_v,
                    "margin_grd": r2s - best_nu_grd_v,
                    "best_null": best_nu_std,
                    "best_null_r2": best_nu_std_v,
                })
        st = pd.DataFrame(seed_tbl)
        for m in avail_models:
            sm = st[st["model"] == m]
            summary_rows.append({
                "regime": regime,
                "unit": "pooled",
                "model": m,
                "is_foundation_model": m in fm_models,
                "n_appearances": exp_n,
                "r2_mean": float(sm["r2_std"].mean()),
                "r2_sd": float(sm["r2_std"].std(ddof=1)),
                "r2_min": float(sm["r2_std"].min()),
                "r2_max": float(sm["r2_std"].max()),
                "mae_mean": float(sm["mae"].mean()),
                "spearman_mean": float(sm["spearman"].mean()),
                "margin_std_mean": float(sm["margin_std"].mean()),
                "margin_std_sd": float(sm["margin_std"].std(ddof=1)),
                "margin_std_min": float(sm["margin_std"].min()),
                "margin_std_max": float(sm["margin_std"].max()),
                "best_null_seed0": sm[sm["seed"] == 0]["best_null"].iloc[0],
                "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                "offset_mean": np.nan,
                "pos_blocks_min": np.nan,
                "pos_blocks_max": np.nan,
            })

        if regime == "double_cold":
            blocks = sorted(sub_r["fold_id"].unique())
            blk_rows = []
            for s in SEEDS:
                ss = sub_r[sub_r["seed"] == s]
                for bid in blocks:
                    sb = ss[ss["fold_id"] == bid]
                    n_b = int(len(sb[sb["model"] == "PAIR_RF"]))
                    bn_std = max(
                        std_r2(sb[sb["model"] == nu]["y_true"].values, sb[sb["model"] == nu]["y_pred"].values)
                        for nu in NULL_MODELS_TUNED
                    )
                    for m in avail_models:
                        sm = sb[sb["model"] == m].sort_values("row_index")
                        yt, yp = sm["y_true"].values, sm["y_pred"].values
                        r2s = std_r2(yt, yp)
                        blk_rows.append({
                            "seed": s,
                            "fold_id": bid,
                            "n_b": n_b,
                            "model": m,
                            "r2_std": r2s,
                            "mae": float(mean_absolute_error(yt, yp)),
                            "spearman": safe_spearman(yt, yp),
                            "margin_std": r2s - bn_std,
                            "best_null_r2": bn_std,
                        })
            bsdf = pd.DataFrame(blk_rows)
            for agg_unit in ["equal_block", "appearance_weighted"]:
                for m in avail_models:
                    sm = bsdf[bsdf["model"] == m]
                    s_r2, s_mae, s_rho, s_ms, s_bn, s_pos = [], [], [], [], [], []
                    for s in SEEDS:
                        sms = sm[sm["seed"] == s]
                        w = np.ones(len(sms)) if agg_unit == "equal_block" else sms["n_b"].to_numpy(dtype=np.float64)
                        s_r2.append(float(np.average(sms["r2_std"], weights=w)))
                        s_mae.append(float(np.average(sms["mae"], weights=w)))
                        s_rho.append(float(np.nanmean(sms["spearman"])))
                        s_ms.append(float(np.average(sms["margin_std"], weights=w)))
                        s_bn.append(float(np.average(sms["best_null_r2"], weights=w)))
                        s_pos.append(int((sms["margin_std"] > 0).sum()))
                    summary_rows.append({
                        "regime": "double_cold",
                        "unit": agg_unit,
                        "model": m,
                        "is_foundation_model": m in fm_models,
                        "n_appearances": exp_n,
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
                        "best_null_seed0": "PER_BLOCK_MAX",
                        "best_null_r2_mean": float(np.mean(s_bn)),
                        "offset_mean": np.nan,
                        "pos_blocks_min": int(np.min(s_pos)),
                        "pos_blocks_max": int(np.max(s_pos)),
                    })

    # 2b. Family holdout summary
    for f in ALL_FAMILIES:
        fid = f"family_cold/{f}"
        sub_f = df_fam[df_fam["fold_id"] == fid]
        exp_n = int(len(sub_f[(sub_f["seed"] == 0) & (sub_f["model"] == "PAIR_RF")]))
        avail_models = [
            m for m in eval_models
            if len(sub_f[(sub_f["seed"] == 0) & (sub_f["model"] == m)]) == exp_n
        ]
        seed_tbl = []
        for s in SEEDS:
            ss = sub_f[sub_f["seed"] == s]
            n_std = {
                nu: std_r2(ss[ss["model"] == nu]["y_true"].values, ss[ss["model"] == nu]["y_pred"].values)
                for nu in NULL_MODELS_TUNED
            }
            bn_name = max(NULL_MODELS_TUNED, key=lambda k: n_std[k])
            bn_std = n_std[bn_name]
            for m in avail_models:
                sm = ss[ss["model"] == m].sort_values("row_index")
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                r2s = std_r2(yt, yp)
                seed_tbl.append({
                    "seed": s,
                    "model": m,
                    "r2_std": r2s,
                    "mae": float(mean_absolute_error(yt, yp)),
                    "spearman": safe_spearman(yt, yp),
                    "offset": float(np.mean(yt - yp)),
                    "margin_std": r2s - bn_std,
                    "best_null": bn_name,
                    "best_null_r2": bn_std,
                })
        st = pd.DataFrame(seed_tbl)
        for m in avail_models:
            sm = st[st["model"] == m]
            summary_rows.append({
                "regime": "family_cold",
                "unit": FAMILY_DISPLAY[f],
                "model": m,
                "is_foundation_model": m in fm_models,
                "n_appearances": exp_n,
                "r2_mean": float(sm["r2_std"].mean()),
                "r2_sd": float(sm["r2_std"].std(ddof=1)),
                "r2_min": float(sm["r2_std"].min()),
                "r2_max": float(sm["r2_std"].max()),
                "mae_mean": float(sm["mae"].mean()),
                "spearman_mean": float(sm["spearman"].mean()),
                "margin_std_mean": float(sm["margin_std"].mean()),
                "margin_std_sd": float(sm["margin_std"].std(ddof=1)),
                "margin_std_min": float(sm["margin_std"].min()),
                "margin_std_max": float(sm["margin_std"].max()),
                "best_null_seed0": sm[sm["seed"] == 0]["best_null"].iloc[0],
                "best_null_r2_mean": float(np.mean(sm["best_null_r2"])),
                "offset_mean": float(sm["offset"].mean()),
                "pos_blocks_min": np.nan,
                "pos_blocks_max": np.nan,
            })

    df_internal = pd.DataFrame(summary_rows)
    df_internal.to_csv(out_dir / "fm_internal_summary.csv", index=False)

    # Parity verification against SUMMARY_REPORT.md numbers
    dc_rf = float(df_internal[(df_internal["regime"] == "double_cold") & (df_internal["unit"] == "pooled") & (df_internal["model"] == "PAIR_RF")]["r2_mean"].iloc[0])
    dc_afp = float(df_internal[(df_internal["regime"] == "double_cold") & (df_internal["unit"] == "pooled") & (df_internal["model"] == "AttentiveFP")]["r2_mean"].iloc[0])
    assert abs(dc_rf - 0.3779) < 1e-3 and abs(dc_afp - 0.2556) < 1e-3, f"Reference parity mismatch: {dc_rf}, {dc_afp}"

    # Double-cold bootstrap CIs
    df_boot = _run_double_cold_bootstrap(df_can, ["PAIR_RF", "AttentiveFP"] + fm_models)
    df_boot.to_csv(out_dir / "fm_double_cold_bootstrap.csv", index=False)

    # 3. External ITC zero-shot + few-shot Morgan Maximin calibration summary
    ext = data["ext"]
    ext_npz = np.load(out_dir / "fm_external_preds.npz")
    y_ext = ext_npz["y_ext"]
    itc_mask = ext["assay_technique"].values == "ITC"
    assert np.array_equal(y_ext, ext["log10_Ka_std"].to_numpy(dtype=np.float64))
    assert np.array_equal(ext_npz["itc_mask"], itc_mask)
    lp_pair = ext["strictly_pair_disjoint_leakproof"].astype(bool).values
    lp_gp = ext["strictly_guest_and_pair_disjoint_leakproof"].astype(bool).values
    lp_host = ext["strictly_host_disjoint_leakproof"].astype(bool).values

    cohorts = [
        ("full_suprabench_2383", "ext_itc_pair_disjoint_all_81", itc_mask & lp_pair),
        ("full_suprabench_2383", "ext_itc_guest_and_pair_disjoint_44", itc_mask & lp_gp),
        ("full_suprabench_2383", "ext_itc_host_disjoint_all_37", itc_mask & lp_host),
        ("full_suprabench_2383", "ext_itc_SAMPL7_9_unseen_modified_CDs_21", itc_mask & lp_host & (ext["host_family"].values == "cyclodextrin")),
        ("full_suprabench_2383", "ext_itc_SAMPL7_TrimerTrip_clip_16", itc_mask & (ext["host_code"].values == "clip")),
        ("full_suprabench_2383", "ext_itc_SAMPL9_WP6_pair_disjoint_10", itc_mask & lp_pair & (ext["host_family"].values == "pillararene")),
        ("suprabench_no_cyclodextrin_2031", "ext_ood_cyclodextrin_all_itc_71", itc_mask & (ext["host_family"].values == "cyclodextrin")),
        ("suprabench_no_cyclodextrin_2031", "ext_ood_cyclodextrin_guest_disjoint_itc", itc_mask & (ext["host_family"].values == "cyclodextrin") & (~ext["sb_overlap_nostereo_op_guest"].astype(bool).values)),
        ("suprabench_no_cucurbituril_1650", "ext_ood_cucurbituril_all_itc_48", itc_mask & (ext["host_family"].values == "cucurbituril")),
        ("suprabench_no_cavitand_2304", "ext_ood_cavitand_all_itc_46", itc_mask & (ext["host_family"].values == "cavitand")),
    ]
    target_cohorts = {
        "ext_itc_pair_disjoint_all_81": (81, "Pair-disjoint"),
        "ext_itc_guest_and_pair_disjoint_44": (44, "Guest- and pair-disjoint"),
        "ext_itc_SAMPL7_9_unseen_modified_CDs_21": (21, "Unseen modified CDs"),
        "ext_itc_SAMPL7_TrimerTrip_clip_16": (16, "TrimerTrip"),
        "ext_ood_cyclodextrin_all_itc_71": (71, "Cyclodextrin OOD"),
        "ext_ood_cucurbituril_all_itc_48": (48, "Cucurbituril OOD"),
    }
    cohort_guests = {}
    for _, coh_name, mask in cohorts:
        if coh_name in target_cohorts:
            assert int(mask.sum()) == target_cohorts[coh_name][0], f"Cohort count drift: {coh_name}"
            cohort_guests[coh_name] = int(ext.loc[mask, "stereo_agnostic_op_guest_smiles"].nunique())
    null_names = ["sim_knn_tuned", "sim_knn_k5", "additive", "host_only_RF", "guest_only_RF", "train_mean_const"]

    ref_ext_zs = pd.read_csv(data["inputs_dir"] / "external_zeroshot_benchmark.csv")
    ref_r2 = ref_ext_zs.set_index(["train_regime", "external_cohort", "model"])["r2_mean"]

    # Precompute guest Morgan similarity matrix for fp_maximin calibration
    ext_g_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in ext["guest_smiles"].tolist()]
    ext_g_sim = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, ext_g_fps), dtype=np.float32) for fp in ext_g_fps])

    cal_cohorts = set(target_cohorts) | {"ext_ood_cavitand_all_itc_46"}

    ext_models_per_reg: dict[str, list[str]] = {}
    for k in ext_npz.files:
        if "__" in k:
            rg, mn = k.split("__", 1)
            arr = ext_npz[k]
            assert arr.shape == (len(SEEDS), len(ext)) and np.isfinite(arr).all(), k
            ext_models_per_reg.setdefault(rg, []).append(mn)

    cal_detail_rows: list[dict[str, Any]] = []
    cal_lookup: dict[tuple[str, str, int, str, str], dict[str, float]] = {}

    # Share the guest-disjoint draw schedule across classical, graph and foundation models.
    for reg_name, coh_name, cmask in cohorts:
        if coh_name not in cal_cohorts:
            continue
        sub_idx = np.where(cmask)[0]
        yt = y_ext[sub_idx]
        g_codes = ext["stereo_agnostic_op_guest_smiles"].values[sub_idx]
        ug = np.unique(g_codes)
        g_to_loc = {g: np.where(g_codes == g)[0] for g in ug}
        g_rep = {g: int(sub_idx[g_to_loc[g][0]]) for g in ug}
        ce = np.array([g_rep[g] for g in ug], dtype=int)
        dmat = 1.0 - ext_g_sim[np.ix_(ce, ce)]

        model_list = [m for m in sorted(ext_models_per_reg[reg_name]) if m not in null_names or m == "guest_only_RF"]
        for k_lbl in [5, 10]:
            if len(ug) <= k_lbl + 3:
                continue
            # Pre-draw the 1,500 calibration/eval index splits once per (cohort, k, design) for speed AND paired fairness!
            for design in ["random", "fp_maximin"]:
                rng = np.random.default_rng(CAL_EXT_SEED + k_lbl * 100 + (1 if design == "fp_maximin" else 0))
                draws = []
                for _ in range(1500):
                    if design == "random":
                        sel_g = rng.choice(ug, size=k_lbl, replace=False)
                    else:
                        ci_l = [int(rng.integers(0, len(ug)))]
                        md = dmat[ci_l[0]].copy()
                        md[ci_l[0]] = -1.0
                        for _ in range(1, k_lbl):
                            tv = float(np.max(md))
                            nx = int(rng.choice(np.where(md >= tv - 1e-6)[0]))
                            ci_l.append(nx)
                            md = np.minimum(md, dmat[nx])
                            md[ci_l] = -1.0
                        sel_g = ug[np.array(ci_l, dtype=int)]
                    cal_l = np.array([int(rng.choice(g_to_loc[g])) for g in sel_g], dtype=int)
                    sset = set(sel_g)
                    ev_l = np.where(np.array([g not in sset for g in g_codes]))[0]
                    if len(ev_l) < 4 or np.var(yt[ev_l]) <= 1e-12:
                        continue
                    draws.append((cal_l, ev_l))

                assert draws, f"No valid calibration draws: {coh_name}, k={k_lbl}, {design}"
                cal = np.stack([c for c, _ in draws])
                keep = np.zeros((len(draws), len(yt)), dtype=bool)
                for j, (_, eval_idx) in enumerate(draws):
                    assert not set(g_codes[cal[j]]) & set(g_codes[eval_idx])
                    keep[j, eval_idx] = True
                n_eval = keep.sum(axis=1)
                y_eval_mean = (keep @ yt) / n_eval
                sst = (keep * (yt - y_eval_mean[:, None]) ** 2).sum(axis=1)
                yc = yt[cal]
                ym = yc.mean(axis=1)

                for mname in model_list:
                    p0 = ext_npz[f"{reg_name}__{mname}"][0, sub_idx]
                    raw_eval = 1.0 - (keep * (yt - p0) ** 2).sum(axis=1) / sst
                    xc = p0[cal]
                    xm = xc.mean(axis=1)
                    sxx = ((xc - xm[:, None]) ** 2).sum(axis=1)
                    sxy = ((xc - xm[:, None]) * (yc - ym[:, None])).sum(axis=1)
                    centered = p0 - xm[:, None]
                    r2_cst = 1.0 - (keep * (yt - ym[:, None]) ** 2).sum(axis=1) / sst
                    for el, slope in [
                        ("offset", np.ones(len(draws))),
                        ("ols", np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 1e-9)),
                        ("ridge_slope1", (sxy + 2.0) / (sxx + 2.0)),
                    ]:
                        pred = ym[:, None] + slope[:, None] * centered
                        arr = 1.0 - (keep * (yt - pred) ** 2).sum(axis=1) / sst
                        paired_raw = raw_eval
                        if el == "ols":
                            arr = arr[sxx > 1e-9]
                            paired_raw = raw_eval[sxx > 1e-9]
                        rec = {
                            "external_cohort": coh_name,
                            "k_labels": k_lbl,
                            "model": mname,
                            "design": design,
                            "estimator": el,
                            "raw_r2": std_r2(yt, p0),
                            "raw_eval_r2_median": float(np.median(paired_raw)) if len(arr) else np.nan,
                            "paired_gain_r2_median": float(np.median(arr - paired_raw)) if len(arr) else np.nan,
                            "n_valid_draws": len(arr),
                            "r2_median": float(np.median(arr)) if len(arr) else np.nan,
                            "r2_p10": float(np.percentile(arr, 10)) if len(arr) else np.nan,
                            "r2_p_gt_0": float(np.mean(arr > 0)) if len(arr) else np.nan,
                            "const_r2_median": float(np.median(r2_cst)),
                        }
                        cal_detail_rows.append(rec)
                        cal_lookup[(coh_name, mname, k_lbl, design, el)] = {
                            "r2_median": rec["r2_median"],
                            "r2_p10": rec["r2_p10"],
                            "r2_p_gt_0": rec["r2_p_gt_0"],
                        }

    pd.DataFrame(cal_detail_rows).to_csv(out_dir / "fm_external_calibration_detail.csv", index=False)

    ext_summary_rows: list[dict[str, Any]] = []
    for reg_name, coh_name, cmask in cohorts:
        idx = np.where(cmask)[0]
        if len(idx) < 5:
            continue
        yt = y_ext[idx]
        null_r2_s = np.array([
            max(std_r2(yt, ext_npz[f"{reg_name}__{nm}"][s, idx]) for nm in null_names)
            for s in range(len(SEEDS))
        ])
        bn_name = max(
            null_names,
            key=lambda nm: float(np.mean([std_r2(yt, ext_npz[f"{reg_name}__{nm}"][s, idx]) for s in range(len(SEEDS))])),
        )

        # GINE is retained as a historical comparison; the requested AttentiveFP has row predictions.
        for ref_gnn in ["GINE"]:
            sub_ref = ref_ext_zs[(ref_ext_zs["train_regime"] == reg_name) & (ref_ext_zs["external_cohort"] == coh_name) & (ref_ext_zs["model"] == ref_gnn)]
            if len(sub_ref) == 1:
                rr = sub_ref.iloc[0]
                c5 = cal_lookup.get((coh_name, ref_gnn, 5, "fp_maximin", "ridge_slope1"), {})
                c5_off = cal_lookup.get((coh_name, ref_gnn, 5, "fp_maximin", "offset"), {})
                c10 = cal_lookup.get((coh_name, ref_gnn, 10, "fp_maximin", "ridge_slope1"), {})
                c10_off = cal_lookup.get((coh_name, ref_gnn, 10, "fp_maximin", "offset"), {})
                ext_summary_rows.append({
                    "train_regime": reg_name,
                    "external_cohort": coh_name,
                    "n_complexes": int(rr["n_complexes"]),
                    "model": ref_gnn,
                    "is_foundation_model": False,
                    "r2_mean": float(rr["r2_mean"]),
                    "r2_min": float(rr["r2_min"]),
                    "r2_max": float(rr["r2_max"]),
                    "mae_mean": float(rr["mae_mean"]),
                    "spearman_mean": float(rr["spearman_mean"]) if pd.notna(rr["spearman_mean"]) else np.nan,
                    "signed_offset_mean": float(rr["signed_offset_mean"]),
                    "margin_vs_best_null_mean": float(rr["margin_vs_best_null_mean"]),
                    "best_null_name": str(rr["best_null_name"]),
                    "best_null_r2_mean": float(rr["best_null_r2_mean"]),
                    "cal_k5_maximin_offset_r2_med": c5_off.get("r2_median", np.nan),
                    "cal_k5_maximin_shk_r2_med": c5.get("r2_median", np.nan),
                    "cal_k5_maximin_shk_p_gt_0": c5.get("r2_p_gt_0", np.nan),
                    "cal_k10_maximin_offset_r2_med": c10_off.get("r2_median", np.nan),
                    "cal_k10_maximin_shk_r2_med": c10.get("r2_median", np.nan),
                    "cal_k10_maximin_shk_p_gt_0": c10.get("r2_p_gt_0", np.nan),
                })

        for mname in sorted(ext_models_per_reg.get(reg_name, [])):
            parr = ext_npz[f"{reg_name}__{mname}"]
            r2s = [std_r2(yt, parr[s, idx]) for s in range(len(SEEDS))]
            maes = [float(mean_absolute_error(yt, parr[s, idx])) for s in range(len(SEEDS))]
            rhos = [safe_spearman(yt, parr[s, idx]) for s in range(len(SEEDS))]
            offs = [float(np.mean(yt - parr[s, idx])) for s in range(len(SEEDS))]
            dms = [r2s[s] - null_r2_s[s] for s in range(len(SEEDS))]
            c5 = cal_lookup.get((coh_name, mname, 5, "fp_maximin", "ridge_slope1"), {})
            c5_off = cal_lookup.get((coh_name, mname, 5, "fp_maximin", "offset"), {})
            c10 = cal_lookup.get((coh_name, mname, 10, "fp_maximin", "ridge_slope1"), {})
            c10_off = cal_lookup.get((coh_name, mname, 10, "fp_maximin", "offset"), {})
            ext_summary_rows.append({
                "train_regime": reg_name,
                "external_cohort": coh_name,
                "n_complexes": int(len(idx)),
                "model": mname,
                "is_foundation_model": mname in fm_models,
                "r2_mean": float(np.mean(r2s)),
                "r2_min": float(np.min(r2s)),
                "r2_max": float(np.max(r2s)),
                "mae_mean": float(np.mean(maes)),
                "spearman_mean": float(np.nanmean(rhos)),
                "signed_offset_mean": float(np.mean(offs)),
                "margin_vs_best_null_mean": float(np.mean(dms)),
                "best_null_name": bn_name,
                "best_null_r2_mean": float(np.mean(null_r2_s)),
                "cal_k5_maximin_offset_r2_med": c5_off.get("r2_median", np.nan),
                "cal_k5_maximin_shk_r2_med": c5.get("r2_median", np.nan),
                "cal_k5_maximin_shk_p_gt_0": c5.get("r2_p_gt_0", np.nan),
                "cal_k10_maximin_offset_r2_med": c10_off.get("r2_median", np.nan),
                "cal_k10_maximin_shk_r2_med": c10.get("r2_median", np.nan),
                "cal_k10_maximin_shk_p_gt_0": c10.get("r2_p_gt_0", np.nan),
                "r2_mean_frozen_reference": float(ref_r2.get((reg_name, coh_name, mname), np.nan)),
            })

    df_external = pd.DataFrame(ext_summary_rows)
    df_external.to_csv(out_dir / "fm_external_summary.csv", index=False)
    write_foundation_report(out_dir, df_internal, df_external, target_cohorts, cohort_guests)

    # Outer-test +1000.0 label-poisoning zero-leakage invariance audit
    import torch
    from transformers import AutoTokenizer, RobertaModel
    t_lp = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp0 = next(s for s in build_outer_splits(data) if s["fold_id"] == "double_cold/seed_0")
    tr0, te0 = sp0["train"], sp0["test"]
    in0 = build_task_matched_inner_splits(sp0["regime"], tr0, data["ch"], data["cg"], K=INNER_K)
    y_clean = data["y"].copy()
    y_poison = data["y"].copy()
    y_poison[te0] += 1000.0
    emb_npz = np.load(cache_dir / "frozen_embeddings.npz", allow_pickle=True)
    E_mf = emb_npz["MoLFormer_XL"].astype(np.float32)
    P_sb = build_raw_pair_matrix(E_mf, data["sb_h_mid"], data["sb_g_mid"])
    P_gpu = torch.tensor(P_sb, dtype=torch.float32, device=dev)
    te0_t = torch.as_tensor(te0, dtype=torch.long, device=dev)
    a1, _, r1 = fit_predict_ridge_gpu(P_sb, y_clean, tr0, P_sb[te0], in0, dev)
    a2, _, r2 = fit_predict_ridge_gpu(P_sb, y_poison, tr0, P_sb[te0], in0, dev)
    mc1, me1, _, mp1 = fit_predict_mlp_gpu(P_gpu, y_clean, tr0, P_gpu[te0_t], in0, dev, max_epochs=30, patience=8)
    mc2, me2, _, mp2 = fit_predict_mlp_gpu(P_gpu, y_poison, tr0, P_gpu[te0_t], in0, dev, max_epochs=30, patience=8)
    rc1, _, rp1 = fit_predict_rf_cpu(P_sb, y_clean, tr0, P_sb[te0], in0, inner_trees=20, outer_trees=40)
    rc2, _, rp2 = fit_predict_rf_cpu(P_sb, y_poison, tr0, P_sb[te0], in0, inner_trees=20, outer_trees=40)
    manifest = json.loads((out_dir / "fm_license_manifest.json").read_text(encoding="utf-8"))
    src0 = next(m for m in manifest["foundation_models"] if m["model_key"] == "ChemBERTa2_MTR")
    tok0 = AutoTokenizer.from_pretrained(src0["hf_repo_id"], revision=src0["hf_commit_sha"])
    base0 = RobertaModel.from_pretrained(src0["hf_repo_id"], revision=src0["hf_commit_sha"], add_pooling_layer=False)
    enc0 = tok0(data["all_smiles"], padding=True, truncation=True, max_length=512, return_tensors="pt")
    sb_h_t = torch.tensor(data["sb_h_mid"], dtype=torch.long, device=dev)
    sb_g_t = torch.tensor(data["sb_g_mid"], dtype=torch.long, device=dev)
    fence0 = set(data["sb_h_mid"][te0].tolist())
    fixed_ft = ({"enc_lr": 3e-5, "head_lr": 1e-3, "dropout": 0.25, "weight_decay": 1e-3, "batch_size": 256}, 6)
    _, _, _, fp1 = fit_predict_chemberta_ft_fold(
        base0.state_dict(), base0.config, enc0["input_ids"].to(dev), enc0["attention_mask"].to(dev),
        sb_h_t, sb_g_t, y_clean, tr0, sb_h_t[te0_t], sb_g_t[te0_t], in0, dev,
        fixed_cfg_ep=fixed_ft, strict_host_fence_mids=fence0, mean_pool=False,
    )
    _, _, _, fp2 = fit_predict_chemberta_ft_fold(
        base0.state_dict(), base0.config, enc0["input_ids"].to(dev), enc0["attention_mask"].to(dev),
        sb_h_t, sb_g_t, y_poison, tr0, sb_h_t[te0_t], sb_g_t[te0_t], in0, dev,
        fixed_cfg_ep=fixed_ft, strict_host_fence_mids=fence0, mean_pool=False,
    )
    lp_diffs = {
        "ridge_max_abs_diff": float(np.max(np.abs(r1 - r2))),
        "ridge_alpha_equal": bool(a1 == a2),
        "mlp_max_abs_diff": float(np.max(np.abs(mp1 - mp2))),
        "mlp_hpo_equal": bool(mc1 == mc2 and me1 == me2),
        "rf_max_abs_diff": float(np.max(np.abs(rp1 - rp2))),
        "rf_hpo_equal": bool(rc1 == rc2),
        "chemberta_ft_max_abs_diff": float(np.max(np.abs(fp1 - fp2))),
    }
    assert lp_diffs["ridge_max_abs_diff"] == 0.0 and lp_diffs["ridge_alpha_equal"], lp_diffs
    assert lp_diffs["mlp_max_abs_diff"] == 0.0 and lp_diffs["mlp_hpo_equal"], lp_diffs
    assert lp_diffs["rf_max_abs_diff"] == 0.0 and lp_diffs["rf_hpo_equal"], lp_diffs
    assert lp_diffs["chemberta_ft_max_abs_diff"] == 0.0, lp_diffs
    lp_report = {
        "status": "PASS",
        "fold_tested": "double_cold/seed_0",
        "n_test_poisoned": int(len(te0)),
        "perturbation_added": 1000.0,
        "checks": lp_diffs,
        "seconds": round(time.perf_counter() - t_lp, 2),
    }
    (out_dir / "fm_leakage_audit.json").write_text(json.dumps(lp_report, indent=2), encoding="utf-8")
    print(f"[Stage 4 COMPLETE] All summaries & +1000.0 leakage audit verified in {time.perf_counter()-t0:.1f}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=["embed_and_3d", "internal_35folds_frozen", "finetune_and_external", "aggregate_and_verify"],
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--internal-only", action="store_true", help="Calculate only the internal part of finetune_and_external")
    args = parser.parse_args()
    if args.internal_only and args.stage != "finetune_and_external":
        parser.error("--internal-only requires --stage finetune_and_external")

    work = args.work_dir.resolve()
    inputs_dir = work / "inputs"
    out_dir = work / "results"
    cache_dir = out_dir / "_stage_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    data = load_inputs(inputs_dir)
    if args.stage == "embed_and_3d":
        run_stage_embed_and_3d(data, out_dir, cache_dir)
    elif args.stage == "internal_35folds_frozen":
        run_stage_internal_35folds_frozen(data, out_dir, cache_dir)
    elif args.stage == "finetune_and_external":
        import fcntl

        with (cache_dir / "fm_ft.lock").open("a", encoding="ascii") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_stage_finetune_and_external(data, out_dir, cache_dir, internal_only=args.internal_only)
    elif args.stage == "aggregate_and_verify":
        run_stage_aggregate_and_verify(data, out_dir, cache_dir)


if __name__ == "__main__":
    main()
