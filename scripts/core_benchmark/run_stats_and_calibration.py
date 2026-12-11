#!/usr/bin/env python3
"""Deterministic Statistical Inference, Paradox Decompositions & Few-Shot Calibration.

Evaluates inductive nested cold-split benchmarks across all 35 outer splits and 140 inner folds.

Implements:
1. Entity-clustered bootstrap 95% CIs (B=3,000, seed=20261205) over saved canonical
   predictions: Host-cluster, Guest-cluster, and Owen (2007) crossed entity bootstrap,
   with standard unguarded R^2 as primary metric (plus guarded sensitivity) and
   per-draw re-selection of the hardest null (plus fixed-null sensitivity).
2. Exact E1 training-purge vs. size-matched random-purge per-model decomposition.
3. Exact AttentiveFP / PAIR_RF / GINE pooled vs. equal-block vs. appearance-weighted
   aggregation sign-flip decomposition.
4. Strict few-shot family calibration across k in {1, 3, 5, 10, 20} (2,000 draws,
   seed=20261205) for cyclodextrin, cucurbituril, calixarene, and miscellaneous hosts
   under three strict regimes:
     (i)   Guest- & Pair-Disjoint (k distinct canonical guests, 1 label each)
     (ii)  Pair-Disjoint (k distinct canonical (host, guest) pairs, 1 label each)
     (iii) Equal-Budget (k labels) Host-Disjoint (k labels drawn from sampled hosts,
           evaluated strictly on remaining unseen hosts)
   comparing PAIR_RF+offset, PAIR_RF+OLS, guest_only_RF+offset, and same-budget
   calibration-mean constant baseline under standard unguarded R^2 and MAE.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 20261205
B_BOOT = 3000
N_CAL_DRAWS = 2000
K_GRID = [1, 3, 5, 10, 20]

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

NULL_MODELS = [
    "sim_knn_k5",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
SUPERVISED_MODELS = [
    "PAIR_RF",
    "ECFP_RF",
    "3D_pair_RF",
    "XGB_pair",
    "XGB_ecfp",
    "LGBM_pair",
    "LGBM_ecfp",
    "GINE",
    "AttentiveFP",
]
FAMILY_DISPLAY = {
    "cyclodextrin": "cyclodextrin",
    "cucurbituril": "cucurbituril",
    "calixarene": "calixarene",
    "other": "miscellaneous_hosts",
}


def weighted_r2(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> float:
    """Standard unguarded weighted R^2."""
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return np.nan
    ybar = float(np.sum(w * y) / wsum)
    sst = float(np.sum(w * (y - ybar) ** 2))
    if sst <= 1e-12:
        return np.nan
    sse = float(np.sum(w * (y - yhat) ** 2))
    return 1.0 - sse / sst


def weighted_std(x: np.ndarray, w: np.ndarray) -> float:
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return 0.0
    mu = float(np.sum(w * x) / wsum)
    var = float(np.sum(w * (x - mu) ** 2) / wsum)
    return float(np.sqrt(max(var, 0.0)))


def vectorized_weighted_r2(
    y: np.ndarray, yhat_mat: np.ndarray, W: np.ndarray
) -> np.ndarray:
    """Compute weighted standard R^2 for (M, N) predictions over (B, N) weight matrix.

    Returns array of shape (B, M).
    """
    # W: (B, N), y: (N,), yhat_mat: (M, N)
    wsum = W.sum(axis=1)  # (B,)
    valid = wsum > 0
    ybar = np.zeros_like(wsum)
    ybar[valid] = (W[valid] @ y) / wsum[valid]
    # SST[b] = sum_i W[b,i] * (y[i] - ybar[b])^2 = sum_i W[b,i]*y[i]^2 - wsum[b]*ybar[b]^2
    wy2 = W @ (y ** 2)
    sst = np.maximum(wy2 - wsum * (ybar ** 2), 0.0)
    err2 = (y[None, :] - yhat_mat) ** 2  # (M, N)
    sse = W @ err2.T  # (B, M)
    out = np.full(sse.shape, np.nan, dtype=np.float64)
    ok = sst > 1e-12
    out[ok] = 1.0 - sse[ok] / sst[ok, None]
    return out


def vectorized_weighted_std(yhat_mat: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Compute weighted population SD for (M, N) predictions over (B, N) weight matrix."""
    wsum = W.sum(axis=1, keepdims=True)
    safe = np.where(wsum > 0, wsum, 1.0)
    mu = (W @ yhat_mat.T) / safe
    ex2 = (W @ (yhat_mat ** 2).T) / safe
    var = np.maximum(ex2 - mu ** 2, 0.0)
    return np.sqrt(var)


def draw_cluster_weights(
    h_codes: np.ndarray,
    n_h: int,
    g_codes: np.ndarray,
    n_g: int,
    scheme: str,
    B: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return float64 weight matrix W of shape (B, N) binding identical canonical entities."""
    if scheme == "host_cluster":
        # Multinomial draws of n_h hosts with replacement
        mh = rng.multinomial(n_h, np.full(n_h, 1.0 / n_h), size=B).astype(np.float64)
        return mh[:, h_codes]
    if scheme == "guest_cluster":
        mg = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(np.float64)
        return mg[:, g_codes]
    if scheme == "owen_crossed":
        # Owen (2007, Ann. Appl. Stat. 1(2), 10.1214/07-AOAS122) pigeonhole / crossed bootstrap:
        # independent host and guest resamplings with product weights M_{h(i)} * N_{g(i)}.
        mh = rng.multinomial(n_h, np.full(n_h, 1.0 / n_h), size=B).astype(np.float64)
        mg = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(np.float64)
        return mh[:, h_codes] * mg[:, g_codes]
    raise ValueError(f"Unknown scheme: {scheme}")


def run_entity_bootstrap() -> pd.DataFrame:
    """Part 1: Entity-clustered bootstrap CIs on frozen canonical predictions."""
    print("[1/4] Running entity-clustered bootstrap CIs (B=3000)...", flush=True)
    cpu = pd.read_csv(SCRUB_ROOT / "results/canonical_cpu/run_a/predictions_cpu.csv")
    gnn = pd.read_csv(SCRUB_ROOT / "results/canonical_gnn_run_a/predictions_gnn.csv")
    all_df = pd.concat([cpu, gnn], ignore_index=True)

    all_models = SUPERVISED_MODELS + NULL_MODELS
    null_idx = [all_models.index(m) for m in NULL_MODELS]

    rows_out: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)

    for split in ["host_cold", "guest_cold", "double_cold"]:
        sp = all_df[all_df["split"] == split].copy()
        # Canonical ordering by (block_id, row_index)
        ref = (
            sp[sp["model"] == "PAIR_RF"]
            .sort_values(["block_id", "row_index"])
            .reset_index(drop=True)
        )
        N = len(ref)
        y = ref["y_true"].to_numpy(dtype=np.float64)
        h_codes, h_uniques = pd.factorize(ref["canonical_host_sha256"], sort=True)
        g_codes, g_uniques = pd.factorize(ref["canonical_guest_sha256"], sort=True)
        n_h, n_g = len(h_uniques), len(g_uniques)
        n_unique_rows = int(ref["row_index"].nunique())
        n_unique_pairs = int(
            ref[["canonical_host_sha256", "canonical_guest_sha256"]]
            .drop_duplicates()
            .shape[0]
        )

        # Build aligned prediction matrix (M, N)
        yhat_mat = np.zeros((len(all_models), N), dtype=np.float64)
        for mi, m in enumerate(all_models):
            sub = (
                sp[sp["model"] == m]
                .sort_values(["block_id", "row_index"])
                .reset_index(drop=True)
            )
            assert len(sub) == N and (sub["row_index"].values == ref["row_index"].values).all()
            assert (sub["block_id"].values == ref["block_id"].values).all()
            yhat_mat[mi] = sub["y_pred"].to_numpy(dtype=np.float64)

        # Point estimates (pooled, standard unguarded R^2)
        w1 = np.ones((1, N), dtype=np.float64)
        pt_r2 = vectorized_weighted_r2(y, yhat_mat, w1)[0]
        pt_sd = vectorized_weighted_std(yhat_mat, w1)[0]
        pt_null_r2 = pt_r2[null_idx]
        pt_best_null_local = int(np.nanargmax(pt_null_r2))
        pt_best_null_name = NULL_MODELS[pt_best_null_local]
        pt_best_null_val = float(pt_null_r2[pt_best_null_local])

        # Also point guarded best null
        pt_null_g = np.where(pt_sd[null_idx] > 1e-9, pt_null_r2, np.nan)
        pt_best_null_g_val = float(np.nanmax(pt_null_g))

        # Block index mapping for double_cold equal-block bootstrap
        blocks = sorted(ref["block_id"].unique()) if split == "double_cold" else []
        block_masks = [
            np.where(ref["block_id"].values == bid)[0] for bid in blocks
        ]

        # Precompute point equal-block metrics for double_cold
        if split == "double_cold":
            pt_blk_r2 = np.zeros((len(blocks), len(all_models)), dtype=np.float64)
            pt_blk_sd = np.zeros((len(blocks), len(all_models)), dtype=np.float64)
            for bi, idx_b in enumerate(block_masks):
                wb = np.ones((1, len(idx_b)), dtype=np.float64)
                pt_blk_r2[bi] = vectorized_weighted_r2(y[idx_b], yhat_mat[:, idx_b], wb)[0]
                pt_blk_sd[bi] = vectorized_weighted_std(yhat_mat[:, idx_b], wb)[0]
            pt_blk_best_std = np.nanmax(pt_blk_r2[:, null_idx], axis=1)
            pt_blk_best_grd = np.nanmax(
                np.where(pt_blk_sd[:, null_idx] > 1e-9, pt_blk_r2[:, null_idx], np.nan),
                axis=1,
            )
            pt_eq_r2 = pt_blk_r2.mean(axis=0)
            pt_eq_margin_std = (pt_blk_r2 - pt_blk_best_std[:, None]).mean(axis=0)
            pt_eq_margin_grd = (pt_blk_r2 - pt_blk_best_grd[:, None]).mean(axis=0)
            pt_eq_margin_fixed = (
                pt_blk_r2 - pt_blk_r2[:, null_idx[pt_best_null_local]][:, None]
            ).mean(axis=0)

        for scheme in ["host_cluster", "guest_cluster", "owen_crossed"]:
            W = draw_cluster_weights(h_codes, n_h, g_codes, n_g, scheme, B_BOOT, rng)
            # --- POOLED ---
            r2_b = vectorized_weighted_r2(y, yhat_mat, W)  # (B, M)
            sd_b = vectorized_weighted_std(yhat_mat, W)  # (B, M)

            # Re-selected hardest null per draw (standard unguarded)
            best_null_std_b = np.nanmax(r2_b[:, null_idx], axis=1)  # (B,)
            # Re-selected hardest null per draw (guarded sensitivity)
            null_grd_b = np.where(sd_b[:, null_idx] > 1e-9, r2_b[:, null_idx], np.nan)
            best_null_grd_b = np.nanmax(null_grd_b, axis=1)
            # Fixed pooled null sensitivity
            fixed_null_b = r2_b[:, null_idx[pt_best_null_local]]

            for mi, m in enumerate(all_models):
                r2_vec = r2_b[:, mi]
                dm_std = r2_vec - best_null_std_b
                dm_grd = r2_vec - best_null_grd_b
                dm_fix = r2_vec - fixed_null_b
                ok = np.isfinite(r2_vec) & np.isfinite(dm_std)
                ok_g = np.isfinite(dm_grd)
                rows_out.append(
                    {
                        "split": split,
                        "aggregation": "pooled",
                        "bootstrap_scheme": scheme,
                        "model": m,
                        "is_null": m in NULL_MODELS,
                        "n_appearances": N,
                        "n_unique_records": n_unique_rows,
                        "n_unique_canonical_pairs": n_unique_pairs,
                        "n_canonical_hosts": n_h,
                        "n_canonical_guests": n_g,
                        "B_requested": B_BOOT,
                        "B_valid": int(ok.sum()),
                        "point_r2_standard": float(pt_r2[mi]),
                        "boot_r2_mean": float(np.nanmean(r2_vec[ok])),
                        "boot_r2_ci_lo": float(np.nanpercentile(r2_vec[ok], 2.5)),
                        "boot_r2_ci_hi": float(np.nanpercentile(r2_vec[ok], 97.5)),
                        "point_best_null": pt_best_null_name,
                        "point_margin_standard": float(pt_r2[mi] - pt_best_null_val),
                        "boot_margin_reselect_mean": float(np.nanmean(dm_std[ok])),
                        "boot_margin_reselect_ci_lo": float(np.nanpercentile(dm_std[ok], 2.5)),
                        "boot_margin_reselect_ci_hi": float(np.nanpercentile(dm_std[ok], 97.5)),
                        "boot_margin_reselect_p_gt_0": float(np.mean(dm_std[ok] > 0)),
                        "point_margin_guarded": float(pt_r2[mi] - pt_best_null_g_val),
                        "boot_margin_guarded_ci_lo": float(np.nanpercentile(dm_grd[ok_g], 2.5)),
                        "boot_margin_guarded_ci_hi": float(np.nanpercentile(dm_grd[ok_g], 97.5)),
                        "boot_margin_fixed_null_ci_lo": float(np.nanpercentile(dm_fix[ok], 2.5)),
                        "boot_margin_fixed_null_ci_hi": float(np.nanpercentile(dm_fix[ok], 97.5)),
                    }
                )

            # --- EQUAL-BLOCK (double_cold only, reusing exact same entity weights W!) ---
            if split == "double_cold":
                blk_r2_sum = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)
                blk_dm_std_sum = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)
                blk_dm_grd_sum = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)
                blk_dm_fix_sum = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)
                blk_cnt = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)
                blk_cnt_g = np.zeros((B_BOOT, len(all_models)), dtype=np.float64)

                for idx_b in block_masks:
                    Wb = W[:, idx_b]
                    r2_bb = vectorized_weighted_r2(y[idx_b], yhat_mat[:, idx_b], Wb)
                    sd_bb = vectorized_weighted_std(yhat_mat[:, idx_b], Wb)
                    bn_std = np.nanmax(r2_bb[:, null_idx], axis=1, keepdims=True)
                    ng = np.where(sd_bb[:, null_idx] > 1e-9, r2_bb[:, null_idx], np.nan)
                    # Suppress all-NaN slice warnings cleanly
                    has_g = np.any(np.isfinite(ng), axis=1)
                    bn_grd = np.full((B_BOOT, 1), np.nan, dtype=np.float64)
                    if np.any(has_g):
                        bn_grd[has_g, 0] = np.nanmax(ng[has_g], axis=1)
                    fn_b = r2_bb[:, [null_idx[pt_best_null_local]]]

                    ok_b = np.isfinite(r2_bb) & np.isfinite(bn_std)
                    blk_r2_sum += np.where(ok_b, r2_bb, 0.0)
                    blk_dm_std_sum += np.where(ok_b, r2_bb - bn_std, 0.0)
                    blk_dm_fix_sum += np.where(ok_b, r2_bb - fn_b, 0.0)
                    blk_cnt += ok_b.astype(np.float64)

                    ok_bg = np.isfinite(r2_bb) & np.isfinite(bn_grd)
                    blk_dm_grd_sum += np.where(ok_bg, r2_bb - bn_grd, 0.0)
                    blk_cnt_g += ok_bg.astype(np.float64)

                eq_r2_b = np.where(blk_cnt > 0, blk_r2_sum / np.maximum(blk_cnt, 1.0), np.nan)
                eq_dm_std_b = np.where(
                    blk_cnt > 0, blk_dm_std_sum / np.maximum(blk_cnt, 1.0), np.nan
                )
                eq_dm_grd_b = np.where(
                    blk_cnt_g > 0, blk_dm_grd_sum / np.maximum(blk_cnt_g, 1.0), np.nan
                )
                eq_dm_fix_b = np.where(
                    blk_cnt > 0, blk_dm_fix_sum / np.maximum(blk_cnt, 1.0), np.nan
                )

                for mi, m in enumerate(all_models):
                    ok = np.isfinite(eq_dm_std_b[:, mi])
                    ok_g = np.isfinite(eq_dm_grd_b[:, mi])
                    rows_out.append(
                        {
                            "split": split,
                            "aggregation": "equal_block",
                            "bootstrap_scheme": scheme,
                            "model": m,
                            "is_null": m in NULL_MODELS,
                            "n_appearances": N,
                            "n_unique_records": n_unique_rows,
                            "n_unique_canonical_pairs": n_unique_pairs,
                            "n_canonical_hosts": n_h,
                            "n_canonical_guests": n_g,
                            "B_requested": B_BOOT,
                            "B_valid": int(ok.sum()),
                            "point_r2_standard": float(pt_eq_r2[mi]),
                            "boot_r2_mean": float(np.nanmean(eq_r2_b[ok, mi])),
                            "boot_r2_ci_lo": float(np.nanpercentile(eq_r2_b[ok, mi], 2.5)),
                            "boot_r2_ci_hi": float(np.nanpercentile(eq_r2_b[ok, mi], 97.5)),
                            "point_best_null": "PER_BLOCK_MAX",
                            "point_margin_standard": float(pt_eq_margin_std[mi]),
                            "boot_margin_reselect_mean": float(np.nanmean(eq_dm_std_b[ok, mi])),
                            "boot_margin_reselect_ci_lo": float(
                                np.nanpercentile(eq_dm_std_b[ok, mi], 2.5)
                            ),
                            "boot_margin_reselect_ci_hi": float(
                                np.nanpercentile(eq_dm_std_b[ok, mi], 97.5)
                            ),
                            "boot_margin_reselect_p_gt_0": float(
                                np.mean(eq_dm_std_b[ok, mi] > 0)
                            ),
                            "point_margin_guarded": float(pt_eq_margin_grd[mi]),
                            "boot_margin_guarded_ci_lo": float(
                                np.nanpercentile(eq_dm_grd_b[ok_g, mi], 2.5)
                            ),
                            "boot_margin_guarded_ci_hi": float(
                                np.nanpercentile(eq_dm_grd_b[ok_g, mi], 97.5)
                            ),
                            "boot_margin_fixed_null_ci_lo": float(
                                np.nanpercentile(eq_dm_fix_b[ok, mi], 2.5)
                            ),
                            "boot_margin_fixed_null_ci_hi": float(
                                np.nanpercentile(eq_dm_fix_b[ok, mi], 97.5)
                            ),
                        }
                    )

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT_DIR / "bootstrap_cis_canonical_archive.csv", index=False)
    print(f"  Saved bootstrap_cis_canonical_archive.csv ({len(df_out)} rows)", flush=True)
    return df_out


def run_e1_random_purge_decomposition() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part 2: Exact E1 Random-Purge vs. Parent-Purge decomposition."""
    print("[2/4] Computing E1 random-purge vs. parent-purge decomposition...", flush=True)
    e1_dir = SCRUB_ROOT / "additional_analyses/original_run/results/e1_run_01"
    arms = ["baseline", "parent_purge", "random_purge_0", "random_purge_1", "random_purge_2"]
    recs = []
    for b in range(12):
        for arm in arms:
            d = e1_dir / f"block_{b:02d}__{arm}"
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["metrics"]
            mem = json.loads((d / "membership.json").read_text(encoding="utf-8"))
            n_tr = 0
            for k, v in mem.items():
                if isinstance(v, list) and "train" in k.lower():
                    n_tr = len(v)
                    break
            row: dict[str, Any] = {
                "block": b,
                "arm": arm,
                "n_train": n_tr,
                "PAIR_RF_r2_std": m["PAIR_RF"]["standard_r2"],
                "PAIR_RF_r2_grd": m["PAIR_RF"]["guarded_r2"],
                "PAIR_RF_mae": m["PAIR_RF"]["mae"],
            }
            best_std, best_std_name = -1e9, None
            best_grd, best_grd_name = -1e9, None
            for nu in NULL_MODELS:
                rs = m[nu]["standard_r2"]
                rg = m[nu]["guarded_r2"]
                row[f"{nu}_r2_std"] = rs
                row[f"{nu}_r2_grd"] = rg
                if rs is not None and rs > best_std:
                    best_std, best_std_name = rs, nu
                if rg is not None and rg > best_grd:
                    best_grd, best_grd_name = rg, nu
            row["best_null_std_name"] = best_std_name
            row["best_null_std_r2"] = best_std
            row["margin_std"] = row["PAIR_RF_r2_std"] - best_std
            row["best_null_grd_name"] = best_grd_name
            row["best_null_grd_r2"] = best_grd
            row["margin_grd"] = row["PAIR_RF_r2_grd"] - best_grd
            recs.append(row)

    df_blk = pd.DataFrame(recs)
    df_blk.to_csv(OUT_DIR / "e1_purge_per_block.csv", index=False)

    num_cols = [
        "n_train",
        "PAIR_RF_r2_std",
        "PAIR_RF_mae",
        "best_null_std_r2",
        "margin_std",
        "best_null_grd_r2",
        "margin_grd",
    ] + [f"{nu}_r2_std" for nu in NULL_MODELS]
    arm_means = df_blk.groupby("arm")[num_cols].mean().loc[arms]
    # Add 3-arm random mean row
    rp_mean = arm_means.loc[["random_purge_0", "random_purge_1", "random_purge_2"]].mean()
    arm_means.loc["random_purge_mean"] = rp_mean

    base = arm_means.loc["baseline"]
    summary_rows = []
    for arm_name in arm_means.index:
        r = arm_means.loc[arm_name]
        entry = {"arm": arm_name}
        for c in num_cols:
            entry[c] = float(r[c])
            entry[f"delta_vs_baseline__{c}"] = float(r[c] - base[c])
        summary_rows.append(entry)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "e1_purge_arm_summary.csv", index=False)
    print(f"  Saved e1_purge_arm_summary.csv & e1_purge_per_block.csv", flush=True)
    return df_sum, df_blk


def _compute_agg_decomp(
    dc: pd.DataFrame,
    block_col: str,
    null_models: list[str],
    dataset_label: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Compute exact pooled -> equal-block -> appearance-weighted decomposition rows."""
    blocks = sorted(dc[block_col].unique())
    models_check = ["PAIR_RF", "AttentiveFP", "GINE"]

    blk_records = []
    for bid in blocks:
        sub = dc[dc[block_col] == bid]
        n_b = int(len(sub[sub["model"] == "PAIR_RF"]))
        rec: dict[str, Any] = {"dataset": dataset_label, "block_id": bid, "n_appearances": n_b}
        y_b = sub[sub["model"] == "PAIR_RF"]["y_true"].to_numpy(dtype=np.float64)
        rec["y_var_block"] = float(np.var(y_b))
        for m in models_check + null_models:
            sm = sub[sub["model"] == m]
            ym = sm["y_true"].to_numpy(dtype=np.float64)
            pm = sm["y_pred"].to_numpy(dtype=np.float64)
            r2s = weighted_r2(ym, pm, np.ones(len(ym)))
            rec[f"{m}_r2_std"] = r2s
            rec[f"{m}_r2_grd"] = r2s if np.std(pm) > 1e-9 else np.nan
        rec["best_null_std"] = max(rec[f"{nu}_r2_std"] for nu in null_models)
        rec["best_null_grd"] = np.nanmax([rec[f"{nu}_r2_grd"] for nu in null_models])
        blk_records.append(rec)
    bdf = pd.DataFrame(blk_records)

    pool_r2 = {}
    for m in models_check + null_models:
        sm = dc[dc["model"] == m]
        pool_r2[m] = weighted_r2(
            sm["y_true"].to_numpy(dtype=np.float64),
            sm["y_pred"].to_numpy(dtype=np.float64),
            np.ones(len(sm)),
        )
    pool_best_null_name = max(null_models, key=lambda nu: pool_r2[nu])
    pool_best_null_val = pool_r2[pool_best_null_name]
    y_all = dc[dc["model"] == "PAIR_RF"]["y_true"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    w_n = bdf["n_appearances"].to_numpy(dtype=np.float64)
    for m in models_check:
        eq_m = float(bdf[f"{m}_r2_std"].mean())
        aw_m = float(np.average(bdf[f"{m}_r2_std"], weights=w_n))
        eq_fixed_null = float(bdf[f"{pool_best_null_name}_r2_std"].mean())
        eq_bn_std = float(bdf["best_null_std"].mean())
        eq_bn_grd = float(bdf["best_null_grd"].mean())
        aw_bn_std = float(np.average(bdf["best_null_std"], weights=w_n))
        aw_bn_grd = float(np.average(bdf["best_null_grd"], weights=w_n))
        blk_margins_std = bdf[f"{m}_r2_std"] - bdf["best_null_std"]
        blk_margins_grd = bdf[f"{m}_r2_std"] - bdf["best_null_grd"]
        corr_n_std = float(np.corrcoef(w_n, blk_margins_std)[0, 1])
        corr_n_grd = float(np.corrcoef(w_n, blk_margins_grd)[0, 1])
        rows.append(
            {
                "dataset": dataset_label,
                "model": m,
                "pooled_y_var": float(np.var(y_all)),
                "mean_block_y_var": float(bdf["y_var_block"].mean()),
                "pooled_model_r2": float(pool_r2[m]),
                "pooled_best_null_name": pool_best_null_name,
                "pooled_best_null_r2": float(pool_best_null_val),
                "step1_pooled_margin": float(pool_r2[m] - pool_best_null_val),
                "eq_block_model_r2": eq_m,
                "eq_block_fixed_pooled_null_r2": eq_fixed_null,
                "step2_eq_block_margin_vs_fixed_null": float(eq_m - eq_fixed_null),
                "eq_block_per_block_max_null_r2_std": eq_bn_std,
                "jensen_max_null_jump_std": float(eq_bn_std - eq_fixed_null),
                "step3_eq_block_margin_std": float(eq_m - eq_bn_std),
                "step3_eq_block_margin_grd": float(eq_m - eq_bn_grd),
                "aw_model_r2": aw_m,
                "aw_per_block_max_null_r2_std": aw_bn_std,
                "step4_aw_margin_std": float(aw_m - aw_bn_std),
                "step4_aw_margin_grd": float(aw_m - aw_bn_grd),
                "corr_block_size_vs_margin_std": corr_n_std,
                "corr_block_size_vs_margin_grd": corr_n_grd,
                "n_pos_blocks_std": int((blk_margins_std > 0).sum()),
                "n_pos_blocks_grd": int((blk_margins_grd > 0).sum()),
            }
        )
    return rows, bdf


def run_aggregation_decomposition() -> pd.DataFrame:
    """Part 3: Exact AttentiveFP / PAIR_RF / GINE aggregation decomposition.

    Computes both legacy frozen archive (untuned nulls) and, when available in OUT_DIR,
    revised seed-0 canonical double-cold (tuned 6-null envelope) into
    aggregation_decomposition_summary.csv so Table S4 have direct CSV backing.
    """
    print("[3/4] Computing AttentiveFP aggregation sign-flip decomposition...", flush=True)
    cpu = pd.read_csv(SCRUB_ROOT / "results/canonical_cpu/run_a/predictions_cpu.csv")
    gnn = pd.read_csv(SCRUB_ROOT / "results/canonical_gnn_run_a/predictions_gnn.csv")
    dc_archive = pd.concat(
        [cpu[cpu["split"] == "double_cold"], gnn[gnn["split"] == "double_cold"]],
        ignore_index=True,
    )
    rows_archive, bdf_archive = _compute_agg_decomp(dc_archive, "block_id", NULL_MODELS, "legacy_archive_frozen")
    bdf_archive.to_csv(OUT_DIR / "aggregation_decomposition_blocks.csv", index=False)

    all_rows = list(rows_archive)
    rev_path = OUT_DIR / "predictions_revised_canonical.parquet"
    if rev_path.is_file():
        rev = pd.read_parquet(rev_path)
        dc_rev = rev[(rev["regime"] == "double_cold") & (rev["seed"] == 0)].copy()
        tuned_nulls = [
            "sim_knn_tuned",
            "additive",
            "host_only_RF",
            "guest_only_RF",
            "cond_only_RF",
            "source_only_RF",
        ]
        rows_rev, _ = _compute_agg_decomp(dc_rev, "fold_id", tuned_nulls, "revised_seed0")
        all_rows.extend(rows_rev)

    df_agg = pd.DataFrame(all_rows)
    df_agg.to_csv(OUT_DIR / "aggregation_decomposition_summary.csv", index=False)
    print(f"  Saved aggregation_decomposition_summary.csv ({len(df_agg)} rows)", flush=True)
    return df_agg


def run_few_shot_family_calibration() -> pd.DataFrame:
    """Part 4: Strict Guest-&-Pair-Disjoint, Pair-Disjoint & Equal-Budget Host-Disjoint
    Few-Shot Family Calibration."""
    print("[4/4] Running strict few-shot family calibration (2,000 draws x 4 families)...", flush=True)
    fam_pred = pd.read_csv(
        SCRUB_ROOT / "data/released_predictions/predictions_family_cold.csv"
    )
    # Load canonical keys per row_index from canonical fold authority (host_cold covers all 2,383 rows once as test)
    hc_folds = pd.read_csv(
        SCRUB_ROOT / "data/canonical_cpu/folds/folds_host_canonical.csv"
    )
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][
            ["row_index", "canonical_host_sha256", "canonical_guest_sha256"]
        ]
        .drop_duplicates("row_index")
        .set_index("row_index")
    )
    assert len(row_keys) == 2383

    rng = np.random.default_rng(SEED)
    out_rows: list[dict[str, Any]] = []

    for fam_raw, fam_label in FAMILY_DISPLAY.items():
        sub_rf = (
            fam_pred[
                (fam_pred["fold_or_block"] == fam_raw) & (fam_pred["model"] == "PAIR_RF")
            ]
            .sort_values("row_index")
            .reset_index(drop=True)
        )
        sub_g = (
            fam_pred[
                (fam_pred["fold_or_block"] == fam_raw)
                & (fam_pred["model"] == "guest_only_RF")
            ]
            .sort_values("row_index")
            .reset_index(drop=True)
        )
        assert (sub_rf["row_index"].values == sub_g["row_index"].values).all()

        ridx = sub_rf["row_index"].to_numpy()
        y = sub_rf["y_true"].to_numpy(dtype=np.float64)
        p_rf = sub_rf["y_pred"].to_numpy(dtype=np.float64)
        p_g = sub_g["y_pred"].to_numpy(dtype=np.float64)
        h_keys = row_keys.loc[ridx, "canonical_host_sha256"].to_numpy()
        g_keys = row_keys.loc[ridx, "canonical_guest_sha256"].to_numpy()
        pair_keys = np.array([f"{h}|{g}" for h, g in zip(h_keys, g_keys)])

        n_total = len(y)
        u_hosts = np.unique(h_keys)
        u_guests = np.unique(g_keys)
        u_pairs = np.unique(pair_keys)

        # Pre-index by entity
        guest_to_idx = {g: np.where(g_keys == g)[0] for g in u_guests}
        pair_to_idx = {p: np.where(pair_keys == p)[0] for p in u_pairs}
        host_to_idx = {h: np.where(h_keys == h)[0] for h in u_hosts}

        # Raw & oracle metrics
        w1 = np.ones(n_total)
        raw_rf_r2 = weighted_r2(y, p_rf, w1)
        raw_rf_mae = float(np.mean(np.abs(y - p_rf)))
        raw_rf_offset = float(np.mean(y - p_rf))
        oracle_off_r2 = weighted_r2(y, p_rf + raw_rf_offset, w1)
        b_or, a_or = np.polyfit(p_rf, y, 1)
        oracle_lin_r2 = weighted_r2(y, a_or + b_or * p_rf, w1)

        out_rows.append(
            {
                "family": fam_label,
                "regime": "uncalibrated_and_oracle",
                "k_labels": 0,
                "method": "PAIR_RF_raw",
                "n_family_records": n_total,
                "n_canonical_hosts": len(u_hosts),
                "n_canonical_guests": len(u_guests),
                "n_canonical_pairs": len(u_pairs),
                "n_draws_valid": 1,
                "mean_test_n": float(n_total),
                "mean_cal_hosts": 0.0,
                "r2_mean": raw_rf_r2,
                "r2_median": raw_rf_r2,
                "r2_q25": raw_rf_r2,
                "r2_q75": raw_rf_r2,
                "r2_p_gt_0": float(raw_rf_r2 > 0),
                "mae_mean": raw_rf_mae,
                "mae_median": raw_rf_mae,
                "oracle_offset_r2": oracle_off_r2,
                "oracle_ols_r2": oracle_lin_r2,
                "raw_signed_offset": raw_rf_offset,
            }
        )

        for regime in [
            "strict_guest_and_pair_disjoint",
            "strict_pair_disjoint",
            "equal_budget_host_disjoint",
        ]:
            for k in K_GRID:
                if regime == "strict_guest_and_pair_disjoint" and len(u_guests) <= k + 1:
                    continue
                if regime == "strict_pair_disjoint" and len(u_pairs) <= k + 1:
                    continue
                if regime == "equal_budget_host_disjoint" and len(u_hosts) < 2:
                    continue

                methods = [
                    "PAIR_RF_offset",
                    "PAIR_RF_OLS",
                    "guest_only_RF_offset",
                    "cal_mean_constant",
                ]
                r2_store = {m: [] for m in methods}
                mae_store = {m: [] for m in methods}
                test_ns: list[int] = []
                cal_hosts_used: list[int] = []

                for _ in range(N_CAL_DRAWS):
                    if regime == "strict_guest_and_pair_disjoint":
                        sel_g = rng.choice(u_guests, size=k, replace=False)
                        cal_idx = np.array(
                            [int(rng.choice(guest_to_idx[g])) for g in sel_g], dtype=int
                        )
                        sel_g_set = set(sel_g)
                        ev_mask = np.array([g not in sel_g_set for g in g_keys], dtype=bool)
                        n_ch = int(len(set(h_keys[cal_idx])))
                    elif regime == "strict_pair_disjoint":
                        sel_p = rng.choice(u_pairs, size=k, replace=False)
                        cal_idx = np.array(
                            [int(rng.choice(pair_to_idx[p])) for p in sel_p], dtype=int
                        )
                        sel_p_set = set(sel_p)
                        ev_mask = np.array([p not in sel_p_set for p in pair_keys], dtype=bool)
                        n_ch = int(len(set(h_keys[cal_idx])))
                    else:
                        # Equal-budget (k labels) Host-Disjoint:
                        # Shuffle hosts, accumulate hosts until pool has >= k records (while
                        # keeping at least 1 unseen host with >=2 records for evaluation),
                        # then sample EXACTLY k labels from the calibration hosts.
                        perm_h = rng.permutation(u_hosts)
                        cal_pool = []
                        chosen_h = []
                        for h in perm_h:
                            chosen_h.append(h)
                            cal_pool.extend(host_to_idx[h].tolist())
                            if len(cal_pool) >= k:
                                break
                        chosen_set = set(chosen_h)
                        ev_mask = np.array([h not in chosen_set for h in h_keys], dtype=bool)
                        if len(cal_pool) < k or int(ev_mask.sum()) < 2:
                            continue
                        cal_idx = rng.choice(np.array(cal_pool, dtype=int), size=k, replace=False)
                        n_ch = len(chosen_h)

                    ev_idx = np.where(ev_mask)[0]
                    if len(ev_idx) < 2:
                        continue
                    y_ev = y[ev_idx]
                    if np.var(y_ev) <= 1e-12:
                        continue

                    y_cal = y[cal_idx]
                    p_rf_cal = p_rf[cal_idx]
                    p_g_cal = p_g[cal_idx]
                    p_rf_ev = p_rf[ev_idx]
                    p_g_ev = p_g[ev_idx]

                    w_ev = np.ones(len(ev_idx))
                    test_ns.append(len(ev_idx))
                    cal_hosts_used.append(n_ch)

                    # 1. PAIR_RF + mean offset
                    off_rf = float(np.mean(y_cal - p_rf_cal))
                    pred_off_rf = p_rf_ev + off_rf
                    r2_store["PAIR_RF_offset"].append(weighted_r2(y_ev, pred_off_rf, w_ev))
                    mae_store["PAIR_RF_offset"].append(float(np.mean(np.abs(y_ev - pred_off_rf))))

                    # 2. PAIR_RF + OLS (k >= 3 and non-degenerate predictors)
                    if k >= 3 and np.std(p_rf_cal) > 1e-6:
                        b_fit, a_fit = np.polyfit(p_rf_cal, y_cal, 1)
                        pred_ols = a_fit + b_fit * p_rf_ev
                        r2_store["PAIR_RF_OLS"].append(weighted_r2(y_ev, pred_ols, w_ev))
                        mae_store["PAIR_RF_OLS"].append(float(np.mean(np.abs(y_ev - pred_ols))))

                    # 3. guest_only_RF + mean offset
                    off_g = float(np.mean(y_cal - p_g_cal))
                    pred_off_g = p_g_ev + off_g
                    r2_store["guest_only_RF_offset"].append(weighted_r2(y_ev, pred_off_g, w_ev))
                    mae_store["guest_only_RF_offset"].append(
                        float(np.mean(np.abs(y_ev - pred_off_g)))
                    )

                    # 4. Same-budget calibration-mean constant baseline (standard unguarded R^2)
                    pred_const = np.full(len(ev_idx), float(np.mean(y_cal)), dtype=np.float64)
                    r2_store["cal_mean_constant"].append(weighted_r2(y_ev, pred_const, w_ev))
                    mae_store["cal_mean_constant"].append(
                        float(np.mean(np.abs(y_ev - pred_const)))
                    )

                for m in methods:
                    arr_r2 = np.array(r2_store[m], dtype=np.float64)
                    arr_mae = np.array(mae_store[m], dtype=np.float64)
                    if len(arr_r2) == 0:
                        continue
                    out_rows.append(
                        {
                            "family": fam_label,
                            "regime": regime,
                            "k_labels": k,
                            "method": m,
                            "n_family_records": n_total,
                            "n_canonical_hosts": len(u_hosts),
                            "n_canonical_guests": len(u_guests),
                            "n_canonical_pairs": len(u_pairs),
                            "n_draws_valid": int(len(arr_r2)),
                            "mean_test_n": float(np.mean(test_ns)),
                            "mean_cal_hosts": float(np.mean(cal_hosts_used)),
                            "r2_mean": float(np.mean(arr_r2)),
                            "r2_median": float(np.median(arr_r2)),
                            "r2_q25": float(np.percentile(arr_r2, 25)),
                            "r2_q75": float(np.percentile(arr_r2, 75)),
                            "r2_p_gt_0": float(np.mean(arr_r2 > 0)),
                            "mae_mean": float(np.mean(arr_mae)),
                            "mae_median": float(np.median(arr_mae)),
                            "oracle_offset_r2": oracle_off_r2,
                            "oracle_ols_r2": oracle_lin_r2,
                            "raw_signed_offset": raw_rf_offset,
                        }
                    )

    df_cal = pd.DataFrame(out_rows)
    df_cal.to_csv(OUT_DIR / "few_shot_family_calibration.csv", index=False)
    print(f"  Saved few_shot_family_calibration.csv ({len(df_cal)} rows)", flush=True)
    return df_cal


def main() -> None:
    global SCRUB_ROOT, OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Output directory for revision result CSVs.",
    )
    args = parser.parse_args()
    SCRUB_ROOT = args.upstream_scrub_dir.resolve()
    OUT_DIR = args.out_dir.resolve()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_boot = run_entity_bootstrap()
    df_e1, _ = run_e1_random_purge_decomposition()
    df_agg = run_aggregation_decomposition()
    df_cal = run_few_shot_family_calibration()

    elapsed = time.perf_counter() - t0
    print(f"\n=== ALL STATS & CALIBRATION DONE in {elapsed:.2f}s ===", flush=True)

    # Print crisp verification summaries
    print("\n--- KEY BOOTSTRAP CIs (Canonical Double-Cold, PAIR_RF / AttentiveFP / GINE) ---")
    sub = df_boot[
        (df_boot["split"] == "double_cold")
        & (df_boot["model"].isin(["PAIR_RF", "AttentiveFP", "GINE"]))
    ]
    print(
        sub[
            [
                "aggregation",
                "bootstrap_scheme",
                "model",
                "point_margin_standard",
                "boot_margin_reselect_ci_lo",
                "boot_margin_reselect_ci_hi",
                "boot_margin_reselect_p_gt_0",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- KEY CYCLODEXTRIN FEW-SHOT CALIBRATION (k=10) ---")
    cd10 = df_cal[(df_cal["family"] == "cyclodextrin") & (df_cal["k_labels"] == 10)]
    print(
        cd10[
            [
                "regime",
                "method",
                "r2_median",
                "r2_q25",
                "r2_q75",
                "r2_p_gt_0",
                "mae_median",
                "mean_test_n",
                "mean_cal_hosts",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- KEY AGGREGATION DECOMPOSITION ---")
    print(
        df_agg[
            [
                "dataset",
                "model",
                "step1_pooled_margin",
                "step2_eq_block_margin_vs_fixed_null",
                "jensen_max_null_jump_std",
                "step3_eq_block_margin_std",
                "step4_aw_margin_std",
                "corr_block_size_vs_margin_std",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
