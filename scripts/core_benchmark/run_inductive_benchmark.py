#!/usr/bin/env python3
"""Unified Strictly-Inductive & Matched Nested-HPO Benchmark for SupraBench Revision.

Evaluates inductive nested cold-split benchmarks across all 35 outer splits and 140 inner folds.

Key methodological guarantees (per v2 locked revision blueprint):
1. Strict fold-locked preprocessing:
   - Guest-shape 3D descriptor median imputation is computed strictly on each
     training set's embedded guests (from deterministic guest_3d_ledger.tsv; zero
     240s wall-clock cutoff hazard, zero held-out guest leakage).
   - Target standardization (mu, sd) is computed strictly on each fitting split.
2. Strict inductive GNN structure fence:
   - During model.train(), ONLY graphs present in the current training mini-batch
     (or training fold in full-batch bridge) ever enter encoder forward passes.
   - Separate host_encoder and guest_encoder with inductive LayerNorm eliminate
     both held-out test-graph leakage and host/guest BatchNorm EMA conflation.
3. Matched nested cold-split HPO + 100% outer-train refit (5 seeds 0..4):
   - Deterministic count-balanced task-matched K=4 inner cold splits inside every
     outer training set (diagonal K=4 double-cold for double_cold; K=4 host-grouped
     for host_cold & family_cold; K=4 guest-grouped for guest_cold; K=4 KFold for
     row_random). Verified zero inner/outer leakage logged in inner_support_audit.csv.
   - Clean ~12-candidate grid per supervised model AND matched tuning for RF-based
     nulls + sim_knn (k in {1,3,5,10,15}), selected by pooled inner-val MSE.
   - GNN optimal epoch count selected strictly from pooled inner-val MSE curves.
   - Selected configuration refit from scratch on 100% of outer training records
     across 5 fixed seeds (0..4); per-seed means & 5-seed min-max ranges reported
     (never ensemble-averaged predictions).
4. Double-cold stepwise bridge:
   (A) archive historical -> (B) train-only structure fence (legacy hyperparams, 85% fit)
   -> (C) separate host/guest LayerNorm (legacy hyperparams, 85% fit)
   -> (D) full matched-HPO + mini-batch + 100% outer-train refit (5 seeds).
5. Standard unguarded R^2 as primary metric (guarded R^2 kept only as sensitivity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning)

REV_COMPUTE = Path(__file__).resolve().parents[1]
REV_ROOT = REV_COMPUTE.parent
DEFAULT_SCRUB_ROOT = Path(
    os.environ.get(
        "SUPRABENCH_UPSTREAM_DIR",
        str(Path(__file__).resolve().parents[2]),
    )
)
SCRUB_ROOT = DEFAULT_SCRUB_ROOT
OUT_DIR = REV_COMPUTE / "results"
CACHE_DIR = OUT_DIR / "_stage_cache"

SEEDS = [0, 1, 2, 3, 4]
INNER_K = 4
BOOT_SEED = 20261205
B_BOOT = 3000

TREE_SUPERVISED = [
    "PAIR_RF",
    "ECFP_RF",
    "3D_pair_RF",
    "XGB_pair",
    "XGB_ecfp",
    "LGBM_pair",
    "LGBM_ecfp",
]
GNN_SUPERVISED = ["GINE", "AttentiveFP"]
ALL_SUPERVISED = TREE_SUPERVISED + GNN_SUPERVISED
NULL_MODELS_TUNED = [
    "sim_knn_tuned",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
NULL_MODELS_FIXED_K5 = [
    "sim_knn_k5",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
SUPPORTED_FAMILIES = ["cyclodextrin", "cucurbituril", "calixarene", "other"]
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

D3_COLS = [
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


# ---------------------------------------------------------------------------
# Data & Split Construction
# ---------------------------------------------------------------------------
def load_dataset() -> dict[str, Any]:
    cond = pd.read_csv(SCRUB_ROOT / "data/clean/suprabench_bap_clean_cond.csv")
    tab = np.load(SCRUB_ROOT / "data/canonical_cpu/features/tabular_features.npz")
    led = pd.read_csv(
        SCRUB_ROOT / "data/canonical_cpu/features/guest_3d_ledger.tsv", sep="\t"
    )
    hc_folds = pd.read_csv(
        SCRUB_ROOT / "data/canonical_cpu/folds/folds_host_canonical.csv"
    )
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][
            ["row_index", "canonical_host_sha256", "canonical_guest_sha256"]
        ]
        .drop_duplicates("row_index")
        .sort_values("row_index")
    )
    assert len(row_keys) == 2383 and (row_keys["row_index"].values == np.arange(2383)).all()
    assert (led["guest_smiles"].values == tab["unique_guest_smiles"]).all()

    g3_ok = (led["embedding_status"].values == "embedded")
    g3_raw = led[D3_COLS].to_numpy(dtype=np.float32)

    return {
        "cond": cond,
        "y": tab["y"].astype(np.float64),
        "host_index": tab["host_index"].astype(np.int64),
        "guest_index": tab["guest_index"].astype(np.int64),
        "ch": row_keys["canonical_host_sha256"].to_numpy(),
        "cg": row_keys["canonical_guest_sha256"].to_numpy(),
        "family": cond["family"].to_numpy(),
        "X_pair": tab["X_pair"].astype(np.float32),
        "X_ecfp": tab["X_ecfp"].astype(np.float32),
        "X_host": tab["X_host"].astype(np.float32),
        "X_guest": tab["X_guest"].astype(np.float32),
        "X_condition": tab["X_condition"].astype(np.float32),
        "X_source": tab["X_source"].astype(np.float32),
        "HostSim": tab["HostSim"].astype(np.float32),
        "GuestSim": tab["GuestSim"].astype(np.float32),
        "g3_ok": g3_ok,
        "g3_raw": g3_raw,
    }


def make_fold_locked_pair3d(
    data: dict[str, Any], tr: np.ndarray, target_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build 42-d guest-shape features with median computed STRICTLY on tr embedded guests."""
    gi = data["guest_index"]
    g3_ok = data["g3_ok"]
    g3_raw = data["g3_raw"]
    tr_guests = np.unique(gi[tr])
    tr_ok_guests = tr_guests[g3_ok[tr_guests]]
    assert len(tr_ok_guests) > 0, "No embedded guests in training fold"
    med = np.median(g3_raw[tr_ok_guests], axis=0).astype(np.float32)

    def _assemble(idxs: np.ndarray) -> np.ndarray:
        g_ids = gi[idxs]
        ok = g3_ok[g_ids]
        g3 = np.where(ok[:, None], g3_raw[g_ids], med[None, :]).astype(np.float32)
        return np.hstack([data["X_pair"][idxs], g3]).astype(np.float32)

    return _assemble(tr), _assemble(target_idx)


def build_outer_splits(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Load exact frozen canonical outer splits + family_cold + row_random."""
    splits: list[dict[str, Any]] = []

    # 1. Canonical host_cold (5 folds)
    df_h = pd.read_csv(SCRUB_ROOT / "data/canonical_cpu/folds/folds_host_canonical.csv")
    for fi in sorted(df_h["fold_index"].unique()):
        sub = df_h[df_h["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append(
            {
                "regime": "host_cold",
                "fold_id": f"host_cold/fold_{fi}",
                "fold_index": int(fi),
                "train": tr,
                "test": te,
            }
        )

    # 2. Canonical guest_cold (5 folds)
    df_g = pd.read_csv(SCRUB_ROOT / "data/canonical_cpu/folds/folds_guest_canonical.csv")
    for fi in sorted(df_g["fold_index"].unique()):
        sub = df_g[df_g["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append(
            {
                "regime": "guest_cold",
                "fold_id": f"guest_cold/fold_{fi}",
                "fold_index": int(fi),
                "train": tr,
                "test": te,
            }
        )

    # 3. Canonical double_cold (12 blocks)
    df_d = pd.read_csv(SCRUB_ROOT / "data/canonical_cpu/folds/folds_double_canonical.csv")
    for fi in sorted(df_d["fold_index"].unique()):
        sub = df_d[df_d["fold_index"] == fi]
        tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
        te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
        splits.append(
            {
                "regime": "double_cold",
                "fold_id": f"double_cold/seed_{fi}",
                "fold_index": int(fi),
                "train": tr,
                "test": te,
            }
        )

    # 4. Family holdouts (8 operational families, canonical-host verified zero overlap)
    fam = data["family"]
    ch = data["ch"]
    for fi, f in enumerate(ALL_FAMILIES):
        te = np.where(fam == f)[0].astype(np.int64)
        te_ch = set(ch[te])
        # Exclude any row sharing a canonical host with held-out family (verified 0 cross-family)
        tr = np.array([i for i in range(len(fam)) if fam[i] != f and ch[i] not in te_ch], dtype=np.int64)
        assert len(set(ch[tr]) & set(ch[te])) == 0
        splits.append(
            {
                "regime": "family_cold",
                "fold_id": f"family_cold/{f}",
                "fold_index": int(fi),
                "family_raw": f,
                "family_display": FAMILY_DISPLAY[f],
                "supported": f in SUPPORTED_FAMILIES,
                "train": tr,
                "test": te,
            }
        )

    # 5. Row-random 5-fold reference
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

    return splits


def greedy_balanced_group_bins(keys: np.ndarray, K: int) -> np.ndarray:
    """Deterministic largest-first count-balanced assignment of group keys into K bins."""
    uniq, counts = np.unique(keys, return_counts=True)
    # Sort descending by count, tie-break deterministically by key string ascending
    order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), str(uniq[i])))
    bin_totals = [0] * K
    key_to_bin: dict[Any, int] = {}
    for idx in order:
        # Pick smallest bin, tie-break by lowest bin index
        b = int(np.argmin(bin_totals))
        key_to_bin[uniq[idx]] = b
        bin_totals[b] += int(counts[idx])
    return np.array([key_to_bin[k] for k in keys], dtype=np.int64)


def build_task_matched_inner_splits(
    regime: str, tr: np.ndarray, ch: np.ndarray, cg: np.ndarray, K: int = INNER_K
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic count-balanced task-matched inner cold splits inside tr."""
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


def run_stage_audit(data: dict[str, Any], splits: list[dict[str, Any]]) -> pd.DataFrame:
    print("[Stage 0] Auditing outer & task-matched inner cold splits...", flush=True)
    ch, cg = data["ch"], data["cg"]
    rows = []
    for sp in splits:
        tr, te = sp["train"], sp["test"]
        # Verify outer isolation
        h_ov_out = len(set(ch[tr]) & set(ch[te]))
        g_ov_out = len(set(cg[tr]) & set(cg[te]))
        if sp["regime"] in ("host_cold", "family_cold", "double_cold"):
            assert h_ov_out == 0, f"Outer host leak in {sp['fold_id']}"
        if sp["regime"] in ("guest_cold", "double_cold"):
            assert g_ov_out == 0, f"Outer guest leak in {sp['fold_id']}"

        inner = build_task_matched_inner_splits(sp["regime"], tr, ch, cg, INNER_K)
        pooled_val_n = sum(len(v) for _, v in inner)
        for k, (in_fit, in_val) in enumerate(inner):
            rows.append(
                {
                    "regime": sp["regime"],
                    "fold_id": sp["fold_id"],
                    "inner_k": k,
                    "n_outer_train": len(tr),
                    "n_outer_test": len(te),
                    "outer_host_overlap": h_ov_out,
                    "outer_guest_overlap": g_ov_out,
                    "n_inner_fit": len(in_fit),
                    "n_inner_val": len(in_val),
                    "pooled_inner_val_n": pooled_val_n,
                    "n_inner_val_hosts": len(set(ch[in_val])),
                    "n_inner_val_guests": len(set(cg[in_val])),
                    "inner_host_overlap": len(set(ch[in_fit]) & set(ch[in_val])),
                    "inner_guest_overlap": len(set(cg[in_fit]) & set(cg[in_val])),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "inner_support_audit.csv", index=False)
    dc = df[df["regime"] == "double_cold"]
    print(
        f"  Verified {len(splits)} outer folds / {len(df)} inner folds. "
        f"Double-cold min inner_fit={dc['n_inner_fit'].min()}, "
        f"min pooled_inner_val={dc['pooled_inner_val_n'].min()}, "
        f"max inner host/guest overlap=({dc['inner_host_overlap'].max()}, {dc['inner_guest_overlap'].max()})",
        flush=True,
    )
    return df


# ---------------------------------------------------------------------------
# Similarity-kNN & Tabular Models (Matched ~12-Candidate Grids)
# ---------------------------------------------------------------------------
def predict_sim_knn(
    data: dict[str, Any], tr: np.ndarray, te: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    hi, gi, y = data["host_index"], data["guest_index"], data["y"]
    HostSim, GuestSim = data["HostSim"], data["GuestSim"]
    htr, gtr, ytr = hi[tr], gi[tr], y[tr]
    hte, gte = hi[te], gi[te]
    # Vectorized similarity matrix: (len(te), len(tr))
    comb = 0.5 * (HostSim[np.ix_(hte, htr)] + GuestSim[np.ix_(gte, gtr)])
    kk = min(k, comb.shape[1])
    if kk == comb.shape[1]:
        idx = np.broadcast_to(np.arange(kk), comb.shape)
    else:
        idx = np.argpartition(-comb, kk - 1, axis=1)[:, :kk]
    row_ix = np.arange(len(te))[:, None]
    top_sim = comb[row_ix, idx]
    w = top_sim + 1e-6
    preds = np.sum(w * ytr[idx], axis=1) / np.sum(w, axis=1)
    max_sim = np.max(comb, axis=1)
    return preds.astype(np.float64), max_sim.astype(np.float64)


def get_tabular_grids() -> dict[str, list[dict[str, Any]]]:
    rf_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 0.33, 0.6]
        for msl in [1, 2]
        for md in [None, 12]
    ]  # 12 candidates
    rf_lowdim_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 1.0]
        for msl in [1, 3, 5]
        for md in [None, 8]
    ]  # 12 candidates
    rf_source_grid = [
        {"n_estimators": 300, "max_features": 1.0, "min_samples_leaf": msl, "max_depth": None}
        for msl in [1, 3, 5]
    ]  # 3 candidates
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
    ]  # 12 candidates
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
    ]  # 12 candidates
    return {
        "PAIR_RF": rf_grid,
        "ECFP_RF": rf_grid,
        "3D_pair_RF": rf_grid,
        "XGB_pair": xgb_grid,
        "XGB_ecfp": xgb_grid,
        "LGBM_pair": lgb_grid,
        "LGBM_ecfp": lgb_grid,
        "host_only_RF": rf_grid,
        "guest_only_RF": rf_grid,
        "cond_only_RF": rf_lowdim_grid,
        "source_only_RF": rf_source_grid,
    }


def fit_predict_tabular(
    model_name: str,
    cfg: dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    n_jobs: int = -1,
) -> np.ndarray:
    import lightgbm as lgb
    import xgboost as xgb

    if model_name.endswith("_RF"):
        est = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **cfg)
        est.fit(X_tr, y_tr)
        return est.predict(X_te).astype(np.float64)
    if model_name.startswith("XGB_"):
        est = xgb.XGBRegressor(
            tree_method="hist", random_state=seed, n_jobs=n_jobs, verbosity=0, **cfg
        )
        est.fit(X_tr, y_tr)
        return est.predict(X_te).astype(np.float64)
    if model_name.startswith("LGBM_"):
        est = lgb.LGBMRegressor(random_state=seed, n_jobs=n_jobs, verbose=-1, **cfg)
        est.fit(X_tr, y_tr)
        return est.predict(X_te).astype(np.float64)
    raise ValueError(f"Unknown tabular model: {model_name}")


def get_feature_pair(
    model_name: str, data: dict[str, Any], tr: np.ndarray, te: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if model_name == "3D_pair_RF":
        return make_fold_locked_pair3d(data, tr, te)
    key_map = {
        "PAIR_RF": "X_pair",
        "XGB_pair": "X_pair",
        "LGBM_pair": "X_pair",
        "ECFP_RF": "X_ecfp",
        "XGB_ecfp": "X_ecfp",
        "LGBM_ecfp": "X_ecfp",
        "host_only_RF": "X_host",
        "guest_only_RF": "X_guest",
        "cond_only_RF": "X_condition",
        "source_only_RF": "X_source",
    }
    X = data[key_map[model_name]]
    return X[tr], X[te]


def run_stage_trees(data: dict[str, Any], splits: list[dict[str, Any]]) -> None:
    """Stage 2: Nested-HPO + 100% outer-train 5-seed refit for all 13 tabular & similarity models."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_pred_path = CACHE_DIR / "trees_predictions.parquet"
    out_hpo_path = CACHE_DIR / "trees_hpo.csv"
    if out_pred_path.exists() and out_hpo_path.exists():
        print("[Stage 2] Found cached tree predictions & HPO; skipping.", flush=True)
        return

    print(
        f"[Stage 2] Running nested-HPO + 5-seed refit for 13 tabular/null models across {len(splits)} folds...",
        flush=True,
    )
    t0 = time.perf_counter()
    grids = get_tabular_grids()
    tabular_models = [
        "PAIR_RF",
        "ECFP_RF",
        "3D_pair_RF",
        "XGB_pair",
        "XGB_ecfp",
        "LGBM_pair",
        "LGBM_ecfp",
        "host_only_RF",
        "guest_only_RF",
        "cond_only_RF",
        "source_only_RF",
    ]
    y = data["y"]
    ch, cg = data["ch"], data["cg"]
    hi, gi = data["host_index"], data["guest_index"]

    pred_chunks: list[pd.DataFrame] = []
    hpo_rows: list[dict[str, Any]] = []

    for si, sp in enumerate(splits):
        tf0 = time.perf_counter()
        regime = sp["regime"]
        fold_id = sp["fold_id"]
        tr, te = sp["train"], sp["test"]
        inner = build_task_matched_inner_splits(regime, tr, ch, cg, INNER_K)

        # 1. Similarity-kNN tuned (k in {1,3,5,10,15}) + fixed k=5
        k_grid = [1, 3, 5, 10, 15]
        best_k, best_k_mse = 5, 1e18
        for kk in k_grid:
            sse, ntot = 0.0, 0
            for in_fit, in_val in inner:
                pv, _ = predict_sim_knn(data, in_fit, in_val, kk)
                sse += float(np.sum((y[in_val] - pv) ** 2))
                ntot += len(in_val)
            mse = sse / max(ntot, 1)
            if mse < best_k_mse:
                best_k_mse, best_k = mse, kk
        p_k_tuned, ms_tuned = predict_sim_knn(data, tr, te, best_k)
        p_k5, ms_k5 = predict_sim_knn(data, tr, te, 5)
        hpo_rows.append(
            {
                "regime": regime,
                "fold_id": fold_id,
                "model": "sim_knn_tuned",
                "selected_config": json.dumps({"k": best_k}),
                "inner_pooled_mse": best_k_mse,
                "selected_epochs": -1,
            }
        )
        # Store deterministic similarity predictions across all 5 seed slots for clean pairing
        for s in SEEDS:
            for mname, preds_arr, ms_arr in [
                ("sim_knn_tuned", p_k_tuned, ms_tuned),
                ("sim_knn_k5", p_k5, ms_k5),
            ]:
                pred_chunks.append(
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
                            "y_pred": preds_arr,
                            "max_pair_sim": ms_arr,
                        }
                    )
                )

        # 2. All 11 tabular models (7 supervised + 4 RF nulls)
        seed_host_preds: dict[int, np.ndarray] = {}
        seed_guest_preds: dict[int, np.ndarray] = {}
        y_tr_mean = float(np.mean(y[tr]))

        for mname in tabular_models:
            grid = grids[mname]
            best_cfg, best_mse = grid[0], 1e18
            # Pre-extract inner feature matrices once per model
            inner_feats = [
                (get_feature_pair(mname, data, in_fit, in_val), y[in_fit], y[in_val])
                for in_fit, in_val in inner
            ]
            for cfg in grid:
                sse, ntot = 0.0, 0
                for (X_if, X_iv), y_if, y_iv in inner_feats:
                    pv = fit_predict_tabular(mname, cfg, X_if, y_if, X_iv, seed=0, n_jobs=-1)
                    sse += float(np.sum((y_iv - pv) ** 2))
                    ntot += len(y_iv)
                mse = sse / max(ntot, 1)
                if mse < best_mse:
                    best_mse, best_cfg = mse, cfg

            hpo_rows.append(
                {
                    "regime": regime,
                    "fold_id": fold_id,
                    "model": mname,
                    "selected_config": json.dumps(best_cfg, sort_keys=True),
                    "inner_pooled_mse": best_mse,
                    "selected_epochs": -1,
                }
            )
            # Refit on 100% of outer train across 5 fixed seeds
            X_tr_full, X_te_full = get_feature_pair(mname, data, tr, te)
            for s in SEEDS:
                p_te = fit_predict_tabular(
                    mname, best_cfg, X_tr_full, y[tr], X_te_full, seed=s, n_jobs=-1
                )
                if mname == "host_only_RF":
                    seed_host_preds[s] = p_te
                elif mname == "guest_only_RF":
                    seed_guest_preds[s] = p_te
                pred_chunks.append(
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
                            "max_pair_sim": ms_k5,
                        }
                    )
                )

        # 3. Additive null = tuned host_only_RF + tuned guest_only_RF - mean(y_tr)
        for s in SEEDS:
            p_add = seed_host_preds[s] + seed_guest_preds[s] - y_tr_mean
            pred_chunks.append(
                pd.DataFrame(
                    {
                        "regime": regime,
                        "fold_id": fold_id,
                        "fold_index": sp["fold_index"],
                        "model": "additive",
                        "seed": s,
                        "row_index": te,
                        "host_id": hi[te],
                        "guest_id": gi[te],
                        "canonical_host_sha256": ch[te],
                        "canonical_guest_sha256": cg[te],
                        "y_true": y[te],
                        "y_pred": p_add,
                        "max_pair_sim": ms_k5,
                    }
                )
            )

        print(
            f"  Trees fold {si + 1:2d}/{len(splits)} ({fold_id:24s}) done in {time.perf_counter() - tf0:.1f}s",
            flush=True,
        )

    df_preds = pd.concat(pred_chunks, ignore_index=True)
    df_preds.to_parquet(out_pred_path, index=False)
    pd.DataFrame(hpo_rows).to_csv(out_hpo_path, index=False)
    print(
        f"[Stage 2] Completed all trees in {time.perf_counter() - t0:.1f}s ({len(df_preds)} pred rows).",
        flush=True,
    )


# ---------------------------------------------------------------------------
# PyG Inductive GNN Worker Functions (Top-level for Windows spawn safety)
# ---------------------------------------------------------------------------
_WORKER_CACHE: dict[str, Any] = {}


def _get_worker_gpu_data():
    import torch

    if "hp" not in _WORKER_CACHE:
        torch.set_float32_matmul_precision("high")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gr = np.load(SCRUB_ROOT / "data/canonical_cpu/features/graph_features.npz")
        tab = np.load(SCRUB_ROOT / "data/canonical_cpu/features/tabular_features.npz")

        def lp(prefix: str):
            return {
                "x": torch.tensor(gr[f"{prefix}_x"], dtype=torch.float32, device=dev),
                "edge_index": torch.tensor(
                    gr[f"{prefix}_edge_index"], dtype=torch.long, device=dev
                ),
                "edge_attr": torch.tensor(
                    gr[f"{prefix}_edge_attr"], dtype=torch.float32, device=dev
                ),
                "node_ptr": torch.tensor(
                    gr[f"{prefix}_node_ptr"], dtype=torch.long, device=dev
                ),
                "edge_ptr": torch.tensor(
                    gr[f"{prefix}_edge_ptr"], dtype=torch.long, device=dev
                ),
            }

        _WORKER_CACHE["dev"] = dev
        _WORKER_CACHE["hp"] = lp("host")
        _WORKER_CACHE["gp"] = lp("guest")
        _WORKER_CACHE["host_index"] = tab["host_index"].astype(np.int64)
        _WORKER_CACHE["guest_index"] = tab["guest_index"].astype(np.int64)
        _WORKER_CACHE["y"] = tab["y"].astype(np.float32)
    return _WORKER_CACHE


def _slice_packed_gpu(packed, u_ids, dev):
    import torch

    n_start = packed["node_ptr"][u_ids]
    n_end = packed["node_ptr"][u_ids + 1]
    n_counts = n_end - n_start
    total_nodes = int(n_counts.sum().item())
    n_offsets = torch.cumsum(n_counts, 0) - n_counts
    batch_vec = torch.repeat_interleave(torch.arange(len(u_ids), device=dev), n_counts)
    local_node_pos = torch.arange(total_nodes, device=dev) - torch.repeat_interleave(
        n_offsets, n_counts
    )
    orig_node_idx = torch.repeat_interleave(n_start, n_counts) + local_node_pos
    x = packed["x"][orig_node_idx]

    e_start = packed["edge_ptr"][u_ids]
    e_end = packed["edge_ptr"][u_ids + 1]
    e_counts = e_end - e_start
    total_edges = int(e_counts.sum().item())
    if total_edges == 0:
        ei = torch.zeros((2, 0), dtype=torch.long, device=dev)
        ea = torch.zeros((0, packed["edge_attr"].shape[1]), dtype=torch.float32, device=dev)
    else:
        e_offsets = torch.cumsum(e_counts, 0) - e_counts
        local_edge_pos = torch.arange(total_edges, device=dev) - torch.repeat_interleave(
            e_offsets, e_counts
        )
        orig_edge_idx = torch.repeat_interleave(e_start, e_counts) + local_edge_pos
        edge_node_shift = torch.repeat_interleave(n_offsets, e_counts)
        ei = packed["edge_index"][:, orig_edge_idx] + edge_node_shift.unsqueeze(0)
        ea = packed["edge_attr"][orig_edge_idx]
    return x, ei, ea, batch_vec


def _build_gnn_model(
    kind: str, hidden_dim: int, dropout: float, mode: str
):
    """Build GNN model.
    mode:
      - 'shared_bn': legacy shared encoder with BatchNorm1d (for bridge step B)
      - 'separate_ln': separate host & guest encoders with inductive LayerNorm (for bridge step C & primary D)
    """
    import torch
    import torch.nn as nn
    from torch_geometric.nn import AttentiveFP, GINEConv, global_mean_pool

    class GINEEnc(nn.Module):
        def __init__(self, d: int, drop: float, use_bn: bool):
            super().__init__()
            self.lin0 = nn.Linear(48, d)
            self.convs = nn.ModuleList(
                [
                    GINEConv(
                        nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d)),
                        edge_dim=6,
                    )
                    for _ in range(3)
                ]
            )
            self.norms = nn.ModuleList(
                [nn.BatchNorm1d(d) if use_bn else nn.LayerNorm(d) for _ in range(3)]
            )
            self.drop = nn.Dropout(drop)

        def forward(self, x, ei, ea, bv):
            h = self.lin0(x)
            for conv, norm in zip(self.convs, self.norms):
                h = conv(h, ei, ea)
                h = norm(h)
                h = torch.relu(h)
                h = self.drop(h)
            return global_mean_pool(h, bv)

    class AFPEnc(nn.Module):
        def __init__(self, d: int, drop: float):
            super().__init__()
            self.afp = AttentiveFP(
                in_channels=48,
                hidden_channels=d,
                out_channels=d,
                edge_dim=6,
                num_layers=3,
                num_timesteps=2,
                dropout=drop,
            )

        def forward(self, x, ei, ea, bv):
            return self.afp(x, ei, ea, bv)

    class InductivePairNet(nn.Module):
        def __init__(self):
            super().__init__()
            if mode == "shared_bn":
                enc = (
                    GINEEnc(hidden_dim, dropout, use_bn=True)
                    if kind == "GINE"
                    else AFPEnc(hidden_dim, dropout)
                )
                self.host_enc = enc
                self.guest_enc = enc
            else:
                if kind == "GINE":
                    self.host_enc = GINEEnc(hidden_dim, dropout, use_bn=False)
                    self.guest_enc = GINEEnc(hidden_dim, dropout, use_bn=False)
                else:
                    self.host_enc = AFPEnc(hidden_dim, dropout)
                    self.guest_enc = AFPEnc(hidden_dim, dropout)
            head_h = max(128, 2 * hidden_dim)
            self.head = nn.Sequential(
                nn.Linear(4 * hidden_dim, head_h),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_h, 1),
            )

        def forward(self, h_tup, g_tup, inv_h, inv_g):
            he = self.host_enc(*h_tup)
            ge = self.guest_enc(*g_tup)
            a, b = he[inv_h], ge[inv_g]
            return self.head(torch.cat([a, b, a * b, (a - b).abs()], dim=1)).squeeze(1)

    return InductivePairNet()


def _gnn_bridge_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker for Double-Cold Stepwise Bridge steps (B) & (C): legacy full-batch hyperparams
    with STRICT train-only graph fence (85%/15% row-random inner val, max 300 epochs, pat 30)."""
    import torch

    wc = _get_worker_gpu_data()
    dev, hp, gp = wc["dev"], wc["hp"], wc["gp"]
    hi_all, gi_all, y_all = wc["host_index"], wc["guest_index"], wc["y"]

    tr = np.asarray(task["train"], dtype=np.int64)
    te = np.asarray(task["test"], dtype=np.int64)
    seed = int(task["seed"])
    kind = task["model"]
    mode = task["mode"]  # 'shared_bn' (Step B) or 'separate_ln' (Step C)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    perm = np.random.RandomState(seed).permutation(len(tr))
    nval = max(20, int(0.15 * len(tr)))
    val = tr[perm[:nval]]
    trn = tr[perm[nval:]]

    mu = float(y_all[trn].mean())
    sd = float(y_all[trn].std() + 1e-6)

    # STRICT train-only graph fence: build separate graph batches for trn, val, te
    def _prep_set(idxs: np.ndarray):
        h_ids = torch.tensor(hi_all[idxs], dtype=torch.long, device=dev)
        g_ids = torch.tensor(gi_all[idxs], dtype=torch.long, device=dev)
        uh, inv_h = torch.unique(h_ids, return_inverse=True)
        ug, inv_g = torch.unique(g_ids, return_inverse=True)
        return _slice_packed_gpu(hp, uh, dev), _slice_packed_gpu(gp, ug, dev), inv_h, inv_g

    trn_pack = _prep_set(trn)
    val_pack = _prep_set(val)
    te_pack = _prep_set(te)
    # Hard verification that train graph IDs contain ZERO outer-test hosts/guests
    assert len(set(hi_all[trn].tolist()) & set(hi_all[te].tolist())) == 0
    assert len(set(gi_all[trn].tolist()) & set(gi_all[te].tolist())) == 0

    yt_trn = torch.tensor((y_all[trn] - mu) / sd, dtype=torch.float32, device=dev)
    y_val_t = torch.tensor(y_all[val], dtype=torch.float32, device=dev)

    model = _build_gnn_model(kind, hidden_dim=128, dropout=0.1, mode=mode).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best, best_state, wait, best_ep, stop_ep = 1e9, None, 0, 0, 0
    for ep in range(300):
        stop_ep = ep
        model.train()
        opt.zero_grad()
        pred = model(*trn_pack)
        loss = ((pred - yt_trn) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vp = model(*val_pack) * sd + mu
            vmae = float(torch.abs(vp - y_val_t).mean().item())
        if vmae < best - 1e-4:
            best = vmae
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
            best_ep = ep
        else:
            wait += 1
        if wait >= 30:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = (model(*te_pack) * sd + mu).cpu().numpy().astype(np.float64)

    return {
        "step": task["step"],
        "fold_id": task["fold_id"],
        "model": kind,
        "seed": seed,
        "best_epoch": best_ep,
        "stop_epoch": stop_ep,
        "y_pred": preds.tolist(),
    }


def _gnn_fold_hpo_and_refit_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker handling ONE (outer_fold, gnn_model) unit end-to-end on GPU:
    - Evaluates all 12 HPO candidates across all K=4 inner cold folds
    - Selects (best_cfg, selected_epochs) by pooled inner-val MSE across K=4 folds
    - Refits from scratch on 100% of outer_train across 5 fixed seeds (0..4)
    - Returns 5-seed outer-test predictions + HPO record + representative learning curves.
    """
    import torch

    t0 = time.perf_counter()
    wc = _get_worker_gpu_data()
    dev, hp, gp = wc["dev"], wc["hp"], wc["gp"]
    hi_all, gi_all, y_all = wc["host_index"], wc["guest_index"], wc["y"]

    regime = task["regime"]
    fold_id = task["fold_id"]
    fold_index = int(task["fold_index"])
    kind = task["model"]
    tr = np.asarray(task["train"], dtype=np.int64)
    te = np.asarray(task["test"], dtype=np.int64)
    inner_splits = [
        (np.asarray(f, dtype=np.int64), np.asarray(v, dtype=np.int64))
        for f, v in task["inner_splits"]
    ]
    max_epochs = int(task["max_epochs"])
    patience = int(task["patience"])
    batch_size = int(task["batch_size"])
    save_curves = bool(task["save_curves"])

    # Matched 12-candidate grid
    gnn_grid = [
        {"hidden_dim": d, "lr": lr, "dropout": dp, "batch_size": batch_size, "weight_decay": 1e-4}
        for d in [64, 128]
        for lr in [5e-4, 1.5e-3, 3e-3]
        for dp in [0.1, 0.25]
    ]

    def _prep_eval_pack(idxs: np.ndarray):
        h_ids = torch.tensor(hi_all[idxs], dtype=torch.long, device=dev)
        g_ids = torch.tensor(gi_all[idxs], dtype=torch.long, device=dev)
        uh, inv_h = torch.unique(h_ids, return_inverse=True)
        ug, inv_g = torch.unique(g_ids, return_inverse=True)
        return _slice_packed_gpu(hp, uh, dev), _slice_packed_gpu(gp, ug, dev), inv_h, inv_g

    # Pre-pack inner val sets & outer test set once
    inner_val_packs = [_prep_eval_pack(v) for _, v in inner_splits]
    inner_val_y = [torch.tensor(y_all[v], dtype=torch.float32, device=dev) for _, v in inner_splits]
    te_pack = _prep_eval_pack(te)

    def _train_minibatch(
        fit_idx: np.ndarray,
        cfg: dict[str, Any],
        seed: int,
        n_epochs: int,
        val_pack=None,
        val_y=None,
        pat: int | None = None,
        record_curve: bool = False,
    ):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        mu = float(y_all[fit_idx].mean())
        sd = float(y_all[fit_idx].std() + 1e-6)
        hi_f = torch.tensor(hi_all[fit_idx], dtype=torch.long, device=dev)
        gi_f = torch.tensor(gi_all[fit_idx], dtype=torch.long, device=dev)
        yt_f = torch.tensor((y_all[fit_idx] - mu) / sd, dtype=torch.float32, device=dev)
        n_fit = len(fit_idx)
        bs = int(cfg["batch_size"])

        model = _build_gnn_model(
            kind, hidden_dim=int(cfg["hidden_dim"]), dropout=float(cfg["dropout"]), mode="separate_ln"
        ).to(dev)
        opt = torch.optim.AdamW(
            model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1e-5)

        val_sse_curve = np.full(n_epochs, np.nan, dtype=np.float64)
        train_mse_curve = np.full(n_epochs, np.nan, dtype=np.float64)
        best_val_sse = 1e18
        wait = 0
        g_cpu = torch.Generator(device=dev)
        g_cpu.manual_seed(seed + 10007)

        for ep in range(n_epochs):
            model.train()
            perm = torch.randperm(n_fit, generator=g_cpu, device=dev)
            ep_sse = 0.0
            for start in range(0, n_fit, bs):
                bix = perm[start : start + bs]
                uh, inv_h = torch.unique(hi_f[bix], return_inverse=True)
                ug, inv_g = torch.unique(gi_f[bix], return_inverse=True)
                h_tup = _slice_packed_gpu(hp, uh, dev)
                g_tup = _slice_packed_gpu(gp, ug, dev)
                opt.zero_grad(set_to_none=True)
                pred = model(h_tup, g_tup, inv_h, inv_g)
                loss = ((pred - yt_f[bix]) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                if record_curve:
                    ep_sse += float(((pred.detach() * sd + mu) - (yt_f[bix] * sd + mu)).square().sum().item())
            sched.step()
            if record_curve:
                train_mse_curve[ep] = ep_sse / n_fit

            if val_pack is not None:
                model.eval()
                with torch.no_grad():
                    vp = model(*val_pack) * sd + mu
                    vsse = float(((vp - val_y) ** 2).sum().item())
                val_sse_curve[ep] = vsse
                if vsse < best_val_sse - 1e-4:
                    best_val_sse = vsse
                    wait = 0
                else:
                    wait += 1
                if pat is not None and ep >= 14 and wait >= pat:
                    # Forward-fill remaining epochs with last achieved SSE for clean pooled argmin
                    val_sse_curve[ep + 1 :] = vsse
                    break

        return model, mu, sd, val_sse_curve, train_mse_curve

    # --- 1. Inner K=4 HPO Selection ---
    total_val_n = sum(len(v) for _, v in inner_splits)
    best_cfg = gnn_grid[0]
    best_pooled_mse = 1e18
    best_sel_epochs = 40
    best_inner_val_mse_curve = None

    for ci, cfg in enumerate(gnn_grid):
        pooled_sse_by_ep = np.zeros(max_epochs, dtype=np.float64)
        for k, (in_fit, _) in enumerate(inner_splits):
            _, _, _, vsse_curve, _ = _train_minibatch(
                in_fit,
                cfg,
                seed=k,
                n_epochs=max_epochs,
                val_pack=inner_val_packs[k],
                val_y=inner_val_y[k],
                pat=patience,
                record_curve=False,
            )
            pooled_sse_by_ep += vsse_curve
        pooled_mse_by_ep = pooled_sse_by_ep / max(total_val_n, 1)
        ep_idx = int(np.nanargmin(pooled_mse_by_ep))
        cand_mse = float(pooled_mse_by_ep[ep_idx])
        if cand_mse < best_pooled_mse:
            best_pooled_mse = cand_mse
            best_cfg = cfg
            best_sel_epochs = max(10, ep_idx + 1)
            best_inner_val_mse_curve = pooled_mse_by_ep.copy()

    # --- 2. 100% Outer-Train Refit across 5 fixed seeds (0..4) ---
    seed_preds: dict[int, list[float]] = {}
    curve_records: list[dict[str, Any]] = []
    for s in SEEDS:
        model, mu, sd, _, tr_curve = _train_minibatch(
            tr,
            best_cfg,
            seed=s,
            n_epochs=best_sel_epochs,
            val_pack=None,
            val_y=None,
            pat=None,
            record_curve=(save_curves and s == 0),
        )
        model.eval()
        with torch.no_grad():
            p_te = (model(*te_pack) * sd + mu).cpu().numpy().astype(np.float64)
        seed_preds[s] = p_te.tolist()
        if save_curves and s == 0:
            for ep in range(max_epochs):
                curve_records.append(
                    {
                        "regime": regime,
                        "fold_id": fold_id,
                        "model": kind,
                        "epoch": ep + 1,
                        "inner_pooled_val_mse": float(best_inner_val_mse_curve[ep]),
                        "outer_refit_train_mse": float(tr_curve[ep])
                        if ep < best_sel_epochs
                        else np.nan,
                        "selected_epochs": best_sel_epochs,
                    }
                )

    return {
        "regime": regime,
        "fold_id": fold_id,
        "fold_index": fold_index,
        "model": kind,
        "selected_config": json.dumps(best_cfg, sort_keys=True),
        "inner_pooled_mse": best_pooled_mse,
        "selected_epochs": best_sel_epochs,
        "seed_preds": seed_preds,
        "curves": curve_records,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Stage 1: Double-Cold Stepwise Bridge (A -> B -> C -> D)
# ---------------------------------------------------------------------------
def _sync_bridge_cache_noop(bridge_cache: Path) -> None:
    return None


def run_stage_bridge(
    data: dict[str, Any], splits: list[dict[str, Any]], gpu_workers: int
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bridge_cache = CACHE_DIR / "bridge_bc_preds.parquet"
    if bridge_cache.exists():
        print("[Stage 1] Found cached double-cold bridge (B & C); skipping.", flush=True)
        _sync_bridge_cache_noop(bridge_cache)
        return

    print("[Stage 1] Running Double-Cold Stepwise Bridge steps (B) & (C)...", flush=True)
    t0 = time.perf_counter()
    dc_splits = [sp for sp in splits if sp["regime"] == "double_cold"]

    # GNN tasks: 12 blocks x 5 seeds x 2 models x 2 steps (B: shared_bn train-only fence; C: separate_ln) = 240 jobs
    tasks = []
    for step_name, mode in [
        ("B_train_only_fence_legacy_hp", "shared_bn"),
        ("C_separate_hg_layernorm_legacy_hp", "separate_ln"),
    ]:
        for sp in dc_splits:
            for kind in GNN_SUPERVISED:
                for s in SEEDS:
                    tasks.append(
                        {
                            "step": step_name,
                            "fold_id": sp["fold_id"],
                            "model": kind,
                            "mode": mode,
                            "seed": s,
                            "train": sp["train"].tolist(),
                            "test": sp["test"].tolist(),
                        }
                    )

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=gpu_workers) as ex:
        for i, res in enumerate(ex.map(_gnn_bridge_worker, tasks), 1):
            results.append(res)
            if i % 60 == 0 or i == len(tasks):
                print(
                    f"  Bridge GNN jobs {i}/{len(tasks)} done [{time.perf_counter() - t0:.1f}s]",
                    flush=True,
                )

    # Also add fold-locked 3D_pair_RF (legacy RF hyperparams, 5 seeds) to step B for completeness
    sp_map = {sp["fold_id"]: sp for sp in dc_splits}
    y = data["y"]
    chunks = []
    for res in results:
        sp = sp_map[res["fold_id"]]
        te = sp["test"]
        chunks.append(
            pd.DataFrame(
                {
                    "step": res["step"],
                    "fold_id": res["fold_id"],
                    "model": res["model"],
                    "seed": res["seed"],
                    "row_index": te,
                    "y_true": y[te],
                    "y_pred": res["y_pred"],
                    "best_epoch": res["best_epoch"],
                    "stop_epoch": res["stop_epoch"],
                }
            )
        )
    # Fold-locked 3D_pair_RF & legacy PAIR_RF (5 seeds) under step B
    for sp in dc_splits:
        tr, te = sp["train"], sp["test"]
        X3_tr, X3_te = make_fold_locked_pair3d(data, tr, te)
        for s in SEEDS:
            p3 = RandomForestRegressor(
                300, max_features="sqrt", random_state=s, n_jobs=-1
            ).fit(X3_tr, y[tr]).predict(X3_te)
            chunks.append(
                pd.DataFrame(
                    {
                        "step": "B_train_only_fence_legacy_hp",
                        "fold_id": sp["fold_id"],
                        "model": "3D_pair_RF",
                        "seed": s,
                        "row_index": te,
                        "y_true": y[te],
                        "y_pred": p3,
                        "best_epoch": -1,
                        "stop_epoch": -1,
                    }
                )
            )
    pd.concat(chunks, ignore_index=True).to_parquet(bridge_cache, index=False)
    _sync_bridge_cache_noop(bridge_cache)
    print(f"[Stage 1] Bridge (B & C) finished in {time.perf_counter() - t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Full Inductive Nested-HPO + 100% Refit GNNs (CUDA GPU Parallel)
# ---------------------------------------------------------------------------
def run_stage_gnn(
    data: dict[str, Any],
    splits: list[dict[str, Any]],
    gpu_workers: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gnn_job_dir = CACHE_DIR / "gnn_folds"
    gnn_job_dir.mkdir(parents=True, exist_ok=True)
    ch, cg = data["ch"], data["cg"]

    # Build task list (skip already-cached fold-model jobs for bulletproof resume!)
    tasks = []
    for sp in splits:
        inner = build_task_matched_inner_splits(sp["regime"], sp["train"], ch, cg, INNER_K)
        for kind in GNN_SUPERVISED:
            safe_id = sp["fold_id"].replace("/", "__")
            cache_file = gnn_job_dir / f"{safe_id}__{kind}.json"
            if cache_file.exists():
                continue
            tasks.append(
                {
                    "cache_file": str(cache_file),
                    "regime": sp["regime"],
                    "fold_id": sp["fold_id"],
                    "fold_index": sp["fold_index"],
                    "model": kind,
                    "train": sp["train"].tolist(),
                    "test": sp["test"].tolist(),
                    "inner_splits": [(f.tolist(), v.tolist()) for f, v in inner],
                    "max_epochs": max_epochs,
                    "patience": patience,
                    "batch_size": batch_size,
                    "save_curves": (sp["regime"] == "double_cold" and sp["fold_index"] < 3)
                    or (sp["regime"] == "family_cold" and sp["fold_id"] == "family_cold/cyclodextrin"),
                }
            )

    if not tasks:
        print("[Stage 3] All GNN fold-model jobs already cached!", flush=True)
        return

    print(
        f"[Stage 3] Running {len(tasks)} GNN fold-model nested-HPO+5-seed jobs "
        f"(workers={gpu_workers}, bs={batch_size}, max_ep={max_epochs}, pat={patience})...",
        flush=True,
    )
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=gpu_workers) as ex:
        fut_to_task = {ex.submit(_gnn_fold_hpo_and_refit_worker, t): t for t in tasks}
        done = 0
        for fut in concurrent.futures.as_completed(fut_to_task):
            t = fut_to_task[fut]
            res = fut.result()
            cf = Path(t["cache_file"])
            tmp = cf.with_suffix(".tmp")
            tmp.write_text(json.dumps(res), encoding="utf-8")
            os.replace(tmp, cf)
            done += 1
            elapsed = time.perf_counter() - t0
            eta = (elapsed / done) * (len(tasks) - done)
            print(
                f"  GNN {done:2d}/{len(tasks)} | {res['fold_id']:24s} {res['model']:11s} "
                f"| sel_ep={res['selected_epochs']:3d} inner_mse={res['inner_pooled_mse']:.4f} "
                f"| {res['elapsed_s']:.1f}s (wall {elapsed/60:.1f}m, ETA {eta/60:.1f}m)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Stage 4: Aggregation, Bridge Table, Bootstrap CIs, Low-Sim & Summary Report
# ---------------------------------------------------------------------------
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


def run_stage_aggregate(data: dict[str, Any], splits: list[dict[str, Any]]) -> None:
    print("[Stage 4] Aggregating predictions, bridge, bootstrap CIs, low-sim & summary...", flush=True)
    y_all = data["y"]
    hi_all, gi_all = data["host_index"], data["guest_index"]
    ch_all, cg_all = data["ch"], data["cg"]
    fam_all = data["family"]
    sp_map = {sp["fold_id"]: sp for sp in splits}

    # 1. Load trees & assemble GNN cached folds
    df_trees = pd.read_parquet(CACHE_DIR / "trees_predictions.parquet")
    df_hpo_trees = pd.read_csv(CACHE_DIR / "trees_hpo.csv")

    # Lookup max_pair_sim per (fold_id, row_index) from sim_knn_k5
    sim_lookup = (
        df_trees[(df_trees["model"] == "sim_knn_k5") & (df_trees["seed"] == 0)][
            ["fold_id", "row_index", "max_pair_sim"]
        ]
        .set_index(["fold_id", "row_index"])["max_pair_sim"]
    )

    gnn_chunks = []
    gnn_hpo_rows = []
    curve_rows = []
    gnn_job_dir = CACHE_DIR / "gnn_folds"
    for sp in splits:
        safe_id = sp["fold_id"].replace("/", "__")
        te = sp["test"]
        ms_arr = np.array([float(sim_lookup.loc[(sp["fold_id"], int(r))]) for r in te])
        for kind in GNN_SUPERVISED:
            cf = gnn_job_dir / f"{safe_id}__{kind}.json"
            if not cf.exists():
                raise FileNotFoundError(f"Missing GNN job cache: {cf}")
            res = json.loads(cf.read_text(encoding="utf-8"))
            gnn_hpo_rows.append(
                {
                    "regime": res["regime"],
                    "fold_id": res["fold_id"],
                    "model": res["model"],
                    "selected_config": res["selected_config"],
                    "inner_pooled_mse": res["inner_pooled_mse"],
                    "selected_epochs": res["selected_epochs"],
                }
            )
            curve_rows.extend(res["curves"])
            for s in SEEDS:
                gnn_chunks.append(
                    pd.DataFrame(
                        {
                            "regime": res["regime"],
                            "fold_id": res["fold_id"],
                            "fold_index": sp["fold_index"],
                            "model": kind,
                            "seed": s,
                            "row_index": te,
                            "host_id": hi_all[te],
                            "guest_id": gi_all[te],
                            "canonical_host_sha256": ch_all[te],
                            "canonical_guest_sha256": cg_all[te],
                            "y_true": y_all[te],
                            "y_pred": res["seed_preds"][str(s)],
                            "max_pair_sim": ms_arr,
                        }
                    )
                )

    df_gnn = pd.concat(gnn_chunks, ignore_index=True)
    df_all = pd.concat([df_trees, df_gnn], ignore_index=True)
    df_all["family_raw"] = fam_all[df_all["row_index"].to_numpy()]
    df_all["family_display"] = df_all["family_raw"].map(FAMILY_DISPLAY)

    # Save canonical vs family predictions cleanly
    df_can = df_all[df_all["regime"] != "family_cold"]
    df_fam = df_all[df_all["regime"] == "family_cold"]
    df_can.to_parquet(OUT_DIR / "predictions_revised_canonical.parquet", index=False)
    df_can.to_csv(OUT_DIR / "predictions_revised_canonical.csv", index=False)
    df_fam.to_parquet(OUT_DIR / "predictions_revised_family.parquet", index=False)
    df_fam.to_csv(OUT_DIR / "predictions_revised_family.csv", index=False)

    df_hpo = pd.concat([df_hpo_trees, pd.DataFrame(gnn_hpo_rows)], ignore_index=True)
    df_hpo.to_csv(OUT_DIR / "hpo_selected_configs.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT_DIR / "learning_curves.csv", index=False)

    # 2. Compute per-seed & 5-seed summary metrics (Standard unguarded R^2 primary + Guarded sensitivity)
    all_models = ALL_SUPERVISED + NULL_MODELS_TUNED + ["sim_knn_k5"]
    summary_rows = []

    # 2a. Canonical regimes (pooled for row_random/host_cold/guest_cold/double_cold + equal-block & appearance-weighted for double_cold)
    for regime in ["row_random", "host_cold", "guest_cold", "double_cold"]:
        sub_r = df_can[df_can["regime"] == regime]
        # Pooled per seed
        seed_tbl = []
        for s in SEEDS:
            ss = sub_r[sub_r["seed"] == s]
            null_std_scores = {}
            null_grd_scores = {}
            for nu in NULL_MODELS_TUNED:
                sn = ss[ss["model"] == nu]
                null_std_scores[nu] = std_r2(sn["y_true"].values, sn["y_pred"].values)
                null_grd_scores[nu] = grd_r2(sn["y_true"].values, sn["y_pred"].values)
            best_nu_std = max(NULL_MODELS_TUNED, key=lambda k: null_std_scores[k])
            best_nu_std_v = null_std_scores[best_nu_std]
            finite_g = {k: v for k, v in null_grd_scores.items() if np.isfinite(v)}
            best_nu_grd_v = max(finite_g.values()) if finite_g else np.nan
            for m in all_models:
                sm = ss[ss["model"] == m]
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                r2s = std_r2(yt, yp)
                seed_tbl.append(
                    {
                        "seed": s,
                        "model": m,
                        "r2_std": r2s,
                        "r2_grd": grd_r2(yt, yp),
                        "mae": float(mean_absolute_error(yt, yp)),
                        "spearman": safe_spearman(yt, yp),
                        "margin_std": r2s - best_nu_std_v,
                        "margin_grd": r2s - best_nu_grd_v,
                        "best_null": best_nu_std,
                        "best_null_r2": best_nu_std_v,
                    }
                )
        st = pd.DataFrame(seed_tbl)
        for m in all_models:
            sm = st[st["model"] == m]
            summary_rows.append(
                {
                    "regime": regime,
                    "unit": "pooled",
                    "model": m,
                    "n_appearances": int(len(sub_r[(sub_r["seed"] == 0) & (sub_r["model"] == "PAIR_RF")])),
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
                    "margin_grd_mean": float(sm["margin_grd"].mean()),
                    "best_null_seed0": sm[sm["seed"] == 0]["best_null"].iloc[0],
                    "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                }
            )

        # Double-cold block-level aggregations (equal_block & appearance_weighted)
        if regime == "double_cold":
            blocks = sorted(sub_r["fold_id"].unique())
            blk_seed_rows = []
            for s in SEEDS:
                ss = sub_r[sub_r["seed"] == s]
                for bid in blocks:
                    sb = ss[ss["fold_id"] == bid]
                    n_b = int(len(sb[sb["model"] == "PAIR_RF"]))
                    n_std = {
                        nu: std_r2(
                            sb[sb["model"] == nu]["y_true"].values,
                            sb[sb["model"] == nu]["y_pred"].values,
                        )
                        for nu in NULL_MODELS_TUNED
                    }
                    n_grd = {
                        nu: grd_r2(
                            sb[sb["model"] == nu]["y_true"].values,
                            sb[sb["model"] == nu]["y_pred"].values,
                        )
                        for nu in NULL_MODELS_TUNED
                    }
                    bn_std = max(n_std.values())
                    fg = [v for v in n_grd.values() if np.isfinite(v)]
                    bn_grd = max(fg) if fg else np.nan
                    for m in all_models:
                        sm = sb[sb["model"] == m]
                        yt, yp = sm["y_true"].values, sm["y_pred"].values
                        r2s = std_r2(yt, yp)
                        blk_seed_rows.append(
                            {
                                "seed": s,
                                "fold_id": bid,
                                "n_b": n_b,
                                "model": m,
                                "r2_std": r2s,
                                "mae": float(mean_absolute_error(yt, yp)),
                                "spearman": safe_spearman(yt, yp),
                                "margin_std": r2s - bn_std,
                                "margin_grd": r2s - bn_grd,
                                "best_null_r2": bn_std,
                            }
                        )
            bsdf = pd.DataFrame(blk_seed_rows)
            for agg_unit in ["equal_block", "appearance_weighted"]:
                for m in all_models:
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
                    summary_rows.append(
                        {
                            "regime": "double_cold",
                            "unit": agg_unit,
                            "model": m,
                            "n_appearances": 1716,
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
                            "pos_blocks_min": int(np.min(s_pos)),
                            "pos_blocks_max": int(np.max(s_pos)),
                        }
                    )

    # 2b. Family holdouts
    for f in ALL_FAMILIES:
        fid = f"family_cold/{f}"
        sub_f = df_fam[df_fam["fold_id"] == fid]
        seed_tbl = []
        for s in SEEDS:
            ss = sub_f[sub_f["seed"] == s]
            n_std = {
                nu: std_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            n_grd = {
                nu: grd_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in NULL_MODELS_TUNED
            }
            bn_name = max(NULL_MODELS_TUNED, key=lambda k: n_std[k])
            bn_std = n_std[bn_name]
            fg = [v for v in n_grd.values() if np.isfinite(v)]
            bn_grd = max(fg) if fg else np.nan
            for m in all_models:
                sm = ss[ss["model"] == m]
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                r2s = std_r2(yt, yp)
                seed_tbl.append(
                    {
                        "seed": s,
                        "model": m,
                        "r2_std": r2s,
                        "mae": float(mean_absolute_error(yt, yp)),
                        "spearman": safe_spearman(yt, yp),
                        "offset": float(np.mean(yt - yp)),
                        "margin_std": r2s - bn_std,
                        "margin_grd": r2s - bn_grd,
                        "best_null": bn_name,
                        "best_null_r2": bn_std,
                    }
                )
        st = pd.DataFrame(seed_tbl)
        for m in all_models:
            sm = st[st["model"] == m]
            summary_rows.append(
                {
                    "regime": "family_cold",
                    "unit": FAMILY_DISPLAY[f],
                    "model": m,
                    "n_appearances": int(len(sub_f[(sub_f["seed"] == 0) & (sub_f["model"] == "PAIR_RF")])),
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
                    "margin_grd_mean": float(sm["margin_grd"].mean()),
                    "best_null_seed0": sm[sm["seed"] == 0]["best_null"].iloc[0],
                    "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                    "offset_mean": float(sm["offset"].mean()),
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_DIR / "revised_metrics_summary.csv", index=False)

    # 3. Double-Cold Pipeline Comparison Table
    _build_double_cold_bridge_table(df_can, df_summary)

    # 4. Low-Similarity Paired Strata Table (for Fig 4a similarity strata)
    _build_low_sim_revised(df_can)

    # 5. Entity-clustered Bootstrap CIs on Revised Canonical Predictions (seed 0 & 5-seed averaged per-seed CIs)
    _build_revised_bootstrap_cis(df_can)

    print("[Stage 4] All revised tables & diagnostics saved cleanly!", flush=True)


def _build_double_cold_bridge_table(df_can: pd.DataFrame, df_summary: pd.DataFrame) -> None:
    """Build paired Double-Cold Pipeline Comparison CSV."""
    cpu_archive = pd.read_csv(SCRUB_ROOT / "results/canonical_cpu/run_a/predictions_cpu.csv")
    gnn_archive = pd.read_csv(SCRUB_ROOT / "results/canonical_gnn_run_a/predictions_gnn.csv")
    dc_archive = pd.concat(
        [cpu_archive[cpu_archive["split"] == "double_cold"], gnn_archive[gnn_archive["split"] == "double_cold"]],
        ignore_index=True,
    )
    dc_archive_nulls = dc_archive[dc_archive["model"].isin(NULL_MODELS_FIXED_K5)]
    blocks = sorted(dc_archive["block_id"].unique())

    # Precompute archive standard best null per block and pooled (so Steps A, B, C share identical archive null anchor!)
    archive_pool_null = max(
        std_r2(
            dc_archive_nulls[dc_archive_nulls["model"] == nu]["y_true"].values,
            dc_archive_nulls[dc_archive_nulls["model"] == nu]["y_pred"].values,
        )
        for nu in NULL_MODELS_FIXED_K5
    )
    archive_blk_null = {}
    for bid in blocks:
        sb = dc_archive_nulls[dc_archive_nulls["block_id"] == bid]
        archive_blk_null[bid] = max(
            std_r2(sb[sb["model"] == nu]["y_true"].values, sb[sb["model"] == nu]["y_pred"].values)
            for nu in NULL_MODELS_FIXED_K5
        )

    bridge_rows = []
    # Step A: archive historical (1 seed)
    for m in ["PAIR_RF", "3D_pair_RF", "GINE", "AttentiveFP"]:
        sm = dc_archive[dc_archive["model"] == m]
        p_r2 = std_r2(sm["y_true"].values, sm["y_pred"].values)
        p_mae = float(mean_absolute_error(sm["y_true"].values, sm["y_pred"].values))
        eq_r2s = [
            std_r2(
                sm[sm["block_id"] == b]["y_true"].values,
                sm[sm["block_id"] == b]["y_pred"].values,
            )
            for b in blocks
        ]
        eq_mgs = [r - archive_blk_null[b] for r, b in zip(eq_r2s, blocks)]
        bridge_rows.append(
            {
                "bridge_step": "A_archive_historical",
                "model": m,
                "n_seeds": 1,
                "pooled_r2_mean": p_r2,
                "pooled_r2_min": p_r2,
                "pooled_r2_max": p_r2,
                "pooled_margin_std_mean": p_r2 - archive_pool_null,
                "eq_block_r2_mean": float(np.mean(eq_r2s)),
                "eq_block_margin_std_mean": float(np.mean(eq_mgs)),
                "eq_block_margin_std_min": float(np.mean(eq_mgs)),
                "eq_block_margin_std_max": float(np.mean(eq_mgs)),
                "pooled_mae_mean": p_mae,
                "pos_blocks_range": f"{sum(x > 0 for x in eq_mgs)}/12",
                "null_comparator": "archive_fixed_6nulls_std",
            }
        )

    # Steps B & C from bridge cache (5 seeds)
    df_bc = pd.read_parquet(CACHE_DIR / "bridge_bc_preds.parquet")
    for step_name in ["B_train_only_fence_legacy_hp", "C_separate_hg_layernorm_legacy_hp"]:
        sub_s = df_bc[df_bc["step"] == step_name]
        for m in sorted(sub_s["model"].unique()):
            sm_all = sub_s[sub_s["model"] == m]
            p_r2s, p_mgs, eq_r2s_s, eq_mgs_s, p_maes, pos_cnts = [], [], [], [], [], []
            for s in SEEDS:
                sm = sm_all[sm_all["seed"] == s]
                pr2 = std_r2(sm["y_true"].values, sm["y_pred"].values)
                p_r2s.append(pr2)
                p_mgs.append(pr2 - archive_pool_null)
                p_maes.append(float(mean_absolute_error(sm["y_true"].values, sm["y_pred"].values)))
                br2 = [
                    std_r2(
                        sm[sm["fold_id"] == b]["y_true"].values,
                        sm[sm["fold_id"] == b]["y_pred"].values,
                    )
                    for b in blocks
                ]
                bmg = [r - archive_blk_null[b] for r, b in zip(br2, blocks)]
                eq_r2s_s.append(float(np.mean(br2)))
                eq_mgs_s.append(float(np.mean(bmg)))
                pos_cnts.append(sum(x > 0 for x in bmg))
            bridge_rows.append(
                {
                    "bridge_step": step_name,
                    "model": m,
                    "n_seeds": len(SEEDS),
                    "pooled_r2_mean": float(np.mean(p_r2s)),
                    "pooled_r2_min": float(np.min(p_r2s)),
                    "pooled_r2_max": float(np.max(p_r2s)),
                    "pooled_margin_std_mean": float(np.mean(p_mgs)),
                    "eq_block_r2_mean": float(np.mean(eq_r2s_s)),
                    "eq_block_margin_std_mean": float(np.mean(eq_mgs_s)),
                    "eq_block_margin_std_min": float(np.min(eq_mgs_s)),
                    "eq_block_margin_std_max": float(np.max(eq_mgs_s)),
                    "pooled_mae_mean": float(np.mean(p_maes)),
                    "pos_blocks_range": f"{min(pos_cnts)}-{max(pos_cnts)}/12",
                    "null_comparator": "archive_fixed_6nulls_std",
                }
            )

    # Step D: Full revised protocol (from df_summary, 5 seeds, tuned nulls)
    for m in ["PAIR_RF", "3D_pair_RF", "GINE", "AttentiveFP"]:
        sp = df_summary[
            (df_summary["regime"] == "double_cold")
            & (df_summary["unit"] == "pooled")
            & (df_summary["model"] == m)
        ].iloc[0]
        se = df_summary[
            (df_summary["regime"] == "double_cold")
            & (df_summary["unit"] == "equal_block")
            & (df_summary["model"] == m)
        ].iloc[0]
        bridge_rows.append(
            {
                "bridge_step": "D_full_revised_hpo_minibatch_100pct_refit",
                "model": m,
                "n_seeds": len(SEEDS),
                "pooled_r2_mean": float(sp["r2_mean"]),
                "pooled_r2_min": float(sp["r2_min"]),
                "pooled_r2_max": float(sp["r2_max"]),
                "pooled_margin_std_mean": float(sp["margin_std_mean"]),
                "eq_block_r2_mean": float(se["r2_mean"]),
                "eq_block_margin_std_mean": float(se["margin_std_mean"]),
                "eq_block_margin_std_min": float(se["margin_std_min"]),
                "eq_block_margin_std_max": float(se["margin_std_max"]),
                "pooled_mae_mean": float(sp["mae_mean"]),
                "pos_blocks_range": f"{int(se['pos_blocks_min'])}-{int(se['pos_blocks_max'])}/12",
                "null_comparator": "revised_tuned_6nulls_std",
            }
        )

    pd.DataFrame(bridge_rows).to_csv(OUT_DIR / "double_cold_bridge.csv", index=False)


def _build_low_sim_revised(df_can: pd.DataFrame) -> None:
    """Paired similarity-stratum scores strictly from revised canonical double_cold (for Fig 4a)."""
    dc = df_can[df_can["regime"] == "double_cold"].copy()
    dc["sim_bin"] = pd.cut(
        dc["max_pair_sim"],
        bins=[-0.01, 0.4, 0.6, 1.01],
        labels=["<0.4", "0.4-0.6", ">=0.6"],
        right=False,
    )
    models = ["PAIR_RF", "3D_pair_RF", "XGB_pair", "LGBM_pair", "GINE", "AttentiveFP", "sim_knn_k5", "sim_knn_tuned", "additive"]
    rows = []
    # Across similarity bins (5-seed mean & range)
    for bname in ["<0.4", "0.4-0.6", ">=0.6"]:
        sb = dc[dc["sim_bin"] == bname]
        for m in models:
            sm = sb[sb["model"] == m]
            r2s, maes = [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                r2s.append(std_r2(sms["y_true"].values, sms["y_pred"].values))
                maes.append(float(mean_absolute_error(sms["y_true"].values, sms["y_pred"].values)))
            rows.append(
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
    # Per family at max_pair_sim < 0.4 (families with n >= 15)
    low = dc[dc["max_pair_sim"] < 0.4]
    for fam_disp in sorted(low["family_display"].unique()):
        sf = low[low["family_display"] == fam_disp]
        n_f = int(len(sf[(sf["model"] == "PAIR_RF") & (sf["seed"] == 0)]))
        if n_f < 15:
            continue
        for m in models:
            sm = sf[sf["model"] == m]
            r2s, maes = [], []
            for s in SEEDS:
                sms = sm[sm["seed"] == s]
                r2s.append(std_r2(sms["y_true"].values, sms["y_pred"].values))
                maes.append(float(mean_absolute_error(sms["y_true"].values, sms["y_pred"].values)))
            rows.append(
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
    pd.DataFrame(rows).to_csv(OUT_DIR / "low_sim_revised.csv", index=False)


def _build_revised_bootstrap_cis(df_can: pd.DataFrame) -> None:
    """Entity-clustered bootstrap 95% CIs (B=3000) on revised canonical predictions (seed 0 & median seed)."""
    from run_stats_and_calibration import draw_cluster_weights, vectorized_weighted_r2

    all_models = ALL_SUPERVISED + NULL_MODELS_TUNED
    null_idx = [all_models.index(m) for m in NULL_MODELS_TUNED]
    rng = np.random.default_rng(BOOT_SEED)
    out_rows = []

    # Use seed 0 (and also compute across all 5 seeds by averaging seed-level bootstrap draws?
    # To avoid ensemble averaging, compute entity-clustered bootstrap cleanly on seed 0 AND
    # check stability across seeds by reporting seed 0 primary + 5-seed mean of per-seed CIs!)
    for regime in ["host_cold", "guest_cold", "double_cold"]:
        sub_r = df_can[(df_can["regime"] == regime) & (df_can["seed"] == 0)].copy()
        ref = (
            sub_r[sub_r["model"] == "PAIR_RF"]
            .sort_values(["fold_id", "row_index"])
            .reset_index(drop=True)
        )
        N = len(ref)
        y = ref["y_true"].to_numpy(dtype=np.float64)
        h_codes, h_uniques = pd.factorize(ref["canonical_host_sha256"], sort=True)
        g_codes, g_uniques = pd.factorize(ref["canonical_guest_sha256"], sort=True)
        n_h, n_g = len(h_uniques), len(g_uniques)

        yhat_mat = np.zeros((len(all_models), N), dtype=np.float64)
        for mi, m in enumerate(all_models):
            sm = (
                sub_r[sub_r["model"] == m]
                .sort_values(["fold_id", "row_index"])
                .reset_index(drop=True)
            )
            assert (sm["row_index"].values == ref["row_index"].values).all()
            yhat_mat[mi] = sm["y_pred"].to_numpy(dtype=np.float64)

        w1 = np.ones((1, N), dtype=np.float64)
        pt_r2 = vectorized_weighted_r2(y, yhat_mat, w1)[0]
        pt_best_null = float(np.nanmax(pt_r2[null_idx]))

        blocks = sorted(ref["fold_id"].unique()) if regime == "double_cold" else []
        block_masks = [np.where(ref["fold_id"].values == bid)[0] for bid in blocks]
        if regime == "double_cold":
            pt_blk = np.array(
                [
                    vectorized_weighted_r2(y[ix], yhat_mat[:, ix], np.ones((1, len(ix))))[0]
                    for ix in block_masks
                ]
            )
            pt_eq_r2 = pt_blk.mean(axis=0)
            pt_eq_mg = (pt_blk - np.nanmax(pt_blk[:, null_idx], axis=1, keepdims=True)).mean(axis=0)

        for scheme in ["host_cluster", "guest_cluster", "owen_crossed"]:
            W = draw_cluster_weights(h_codes, n_h, g_codes, n_g, scheme, B_BOOT, rng)
            r2_b = vectorized_weighted_r2(y, yhat_mat, W)
            bn_b = np.nanmax(r2_b[:, null_idx], axis=1)
            for mi, m in enumerate(all_models):
                dm = r2_b[:, mi] - bn_b
                ok = np.isfinite(r2_b[:, mi]) & np.isfinite(dm)
                out_rows.append(
                    {
                        "regime": regime,
                        "aggregation": "pooled",
                        "bootstrap_scheme": scheme,
                        "model": m,
                        "seed_evaluated": 0,
                        "n_appearances": N,
                        "n_canonical_hosts": n_h,
                        "n_canonical_guests": n_g,
                        "point_r2": float(pt_r2[mi]),
                        "r2_ci_lo": float(np.nanpercentile(r2_b[ok, mi], 2.5)),
                        "r2_ci_hi": float(np.nanpercentile(r2_b[ok, mi], 97.5)),
                        "point_margin": float(pt_r2[mi] - pt_best_null),
                        "margin_ci_lo": float(np.nanpercentile(dm[ok], 2.5)),
                        "margin_ci_hi": float(np.nanpercentile(dm[ok], 97.5)),
                        "margin_p_gt_0": float(np.mean(dm[ok] > 0)),
                    }
                )
            if regime == "double_cold":
                blk_r2_sum = np.zeros((B_BOOT, len(all_models)))
                blk_dm_sum = np.zeros((B_BOOT, len(all_models)))
                blk_cnt = np.zeros((B_BOOT, len(all_models)))
                for ix in block_masks:
                    r2_bb = vectorized_weighted_r2(y[ix], yhat_mat[:, ix], W[:, ix])
                    bn_bb = np.nanmax(r2_bb[:, null_idx], axis=1, keepdims=True)
                    ok_b = np.isfinite(r2_bb) & np.isfinite(bn_bb)
                    blk_r2_sum += np.where(ok_b, r2_bb, 0.0)
                    blk_dm_sum += np.where(ok_b, r2_bb - bn_bb, 0.0)
                    blk_cnt += ok_b.astype(np.float64)
                eq_r2_b = np.where(blk_cnt > 0, blk_r2_sum / np.maximum(blk_cnt, 1.0), np.nan)
                eq_dm_b = np.where(blk_cnt > 0, blk_dm_sum / np.maximum(blk_cnt, 1.0), np.nan)
                for mi, m in enumerate(all_models):
                    ok = np.isfinite(eq_dm_b[:, mi])
                    out_rows.append(
                        {
                            "regime": regime,
                            "aggregation": "equal_block",
                            "bootstrap_scheme": scheme,
                            "model": m,
                            "seed_evaluated": 0,
                            "n_appearances": N,
                            "n_canonical_hosts": n_h,
                            "n_canonical_guests": n_g,
                            "point_r2": float(pt_eq_r2[mi]),
                            "r2_ci_lo": float(np.nanpercentile(eq_r2_b[ok, mi], 2.5)),
                            "r2_ci_hi": float(np.nanpercentile(eq_r2_b[ok, mi], 97.5)),
                            "point_margin": float(pt_eq_mg[mi]),
                            "margin_ci_lo": float(np.nanpercentile(eq_dm_b[ok, mi], 2.5)),
                            "margin_ci_hi": float(np.nanpercentile(eq_dm_b[ok, mi], 97.5)),
                            "margin_p_gt_0": float(np.mean(eq_dm_b[ok, mi] > 0)),
                        }
                    )
    pd.DataFrame(out_rows).to_csv(OUT_DIR / "bootstrap_cis_revised_canonical.csv", index=False)


def main() -> None:
    global SCRUB_ROOT, OUT_DIR, CACHE_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "audit", "bridge", "trees", "gnn", "aggregate", "bench-gnn"],
        default="all",
    )
    parser.add_argument(
        "--upstream-scrub-dir",
        type=Path,
        default=DEFAULT_SCRUB_ROOT,
        help="Path to repository root directory "
        "(or set SUPRABENCH_UPSTREAM_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REV_COMPUTE / "results",
        help="Output directory for revision results and stage cache.",
    )
    parser.add_argument("--gpu-workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    SCRUB_ROOT = args.upstream_scrub_dir.resolve()
    os.environ["SUPRABENCH_UPSTREAM_DIR"] = str(SCRUB_ROOT)
    OUT_DIR = args.out_dir.resolve()
    CACHE_DIR = OUT_DIR / "_stage_cache"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    splits = build_outer_splits(data)

    if args.stage == "bench-gnn":
        # Benchmark 4 parallel GNN fold-model jobs (2 GINE + 2 AttentiveFP on double_cold seed 0-1)
        ch, cg = data["ch"], data["cg"]
        dc0 = [sp for sp in splits if sp["regime"] == "double_cold"][:2]
        tasks = []
        for sp in dc0:
            inner = build_task_matched_inner_splits("double_cold", sp["train"], ch, cg, INNER_K)
            for kind in GNN_SUPERVISED:
                tasks.append(
                    {
                        "regime": "double_cold",
                        "fold_id": sp["fold_id"],
                        "fold_index": sp["fold_index"],
                        "model": kind,
                        "train": sp["train"].tolist(),
                        "test": sp["test"].tolist(),
                        "inner_splits": [(f.tolist(), v.tolist()) for f, v in inner],
                        "max_epochs": args.max_epochs,
                        "patience": args.patience,
                        "batch_size": args.batch_size,
                        "save_curves": False,
                    }
                )
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.gpu_workers) as ex:
            out = list(ex.map(_gnn_fold_hpo_and_refit_worker, tasks))
        wall = time.perf_counter() - t0
        for r in out:
            print(
                f"  {r['fold_id']} {r['model']:11s}: sel_ep={r['selected_epochs']} "
                f"inner_mse={r['inner_pooled_mse']:.4f} worker_s={r['elapsed_s']:.1f}s",
                flush=True,
            )
        print(
            f"BENCH 4 jobs wall={wall:.1f}s -> projected 70 jobs (35 folds x 2 GNNs) = {wall/4*70/60:.1f} min",
            flush=True,
        )
        return

    if args.stage in ("all", "audit"):
        run_stage_audit(data, splits)
    if args.stage in ("all", "bridge"):
        run_stage_bridge(data, splits, gpu_workers=args.gpu_workers)
    if args.stage in ("all", "trees"):
        run_stage_trees(data, splits)
    if args.stage in ("all", "gnn"):
        run_stage_gnn(
            data,
            splits,
            gpu_workers=args.gpu_workers,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
        )
    if args.stage in ("all", "aggregate"):
        run_stage_aggregate(data, splits)


if __name__ == "__main__":
    main()
