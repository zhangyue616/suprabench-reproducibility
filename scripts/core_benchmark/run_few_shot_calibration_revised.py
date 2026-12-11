#!/usr/bin/env python3
"""Single-threaded strict few-shot family calibration on REVISED family predictions.

Reads:  results/core_benchmark/results/predictions_revised_family.parquet (seed=0 single-model predictions)
Writes: results/core_benchmark/results/few_shot_family_calibration_revised.csv

Evaluates k in {1, 3, 5, 10, 20} (2,000 draws, fixed seed 20261205) across the 4 supported
families (cyclodextrin, cucurbituril, calixarene, miscellaneous_hosts) and 3 strict regimes:
  1. strict_guest_and_pair_disjoint  (k distinct canonical guests, 1 label each; test on unseen guests)
  2. strict_pair_disjoint            (k distinct canonical (host, guest) pairs; test on unseen pairs)
  3. equal_budget_host_disjoint      (k labels drawn from sampled hosts; test on remaining unseen hosts)

Comparators (standard unguarded R^2 and MAE):
  - PAIR_RF_offset, PAIR_RF_OLS (k >= 3)
  - AttentiveFP_offset, AttentiveFP_OLS (k >= 3)
  - guest_only_RF_offset
  - cal_mean_constant (same-budget calibration-mean constant baseline)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

SEED = 20261205
N_DRAWS = 2000
K_GRID = [1, 3, 5, 10, 20]
SUPPORTED = ["cyclodextrin", "cucurbituril", "calixarene", "miscellaneous_hosts"]

REV_COMPUTE = Path(__file__).resolve().parents[1]
RES_DIR = REV_COMPUTE / "results"


def std_r2(y: np.ndarray, p: np.ndarray) -> float:
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst <= 1e-12:
        return np.nan
    sse = float(np.sum((y - p) ** 2))
    return 1.0 - sse / sst


def main() -> None:
    global RES_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REV_COMPUTE / "results",
        help="Directory containing predictions_revised_family.parquet and receiving CSV output.",
    )
    args = parser.parse_args()
    RES_DIR = args.results_dir.resolve()

    t0 = time.perf_counter()
    df = pd.read_parquet(RES_DIR / "predictions_revised_family.parquet")
    df0 = df[df["seed"] == 0].copy()

    rng = np.random.default_rng(SEED)
    out_rows: list[dict[str, Any]] = []

    methods = [
        "PAIR_RF_offset",
        "PAIR_RF_OLS",
        "AttentiveFP_offset",
        "AttentiveFP_OLS",
        "guest_only_RF_offset",
        "cal_mean_constant",
    ]

    for fam in SUPPORTED:
        sf = df0[df0["family_display"] == fam]
        sub_rf = sf[sf["model"] == "PAIR_RF"].sort_values("row_index").reset_index(drop=True)
        sub_afp = sf[sf["model"] == "AttentiveFP"].sort_values("row_index").reset_index(drop=True)
        sub_g = sf[sf["model"] == "guest_only_RF"].sort_values("row_index").reset_index(drop=True)
        assert (sub_rf["row_index"].values == sub_afp["row_index"].values).all()
        assert (sub_rf["row_index"].values == sub_g["row_index"].values).all()

        y = sub_rf["y_true"].to_numpy(dtype=np.float64)
        p_rf = sub_rf["y_pred"].to_numpy(dtype=np.float64)
        p_afp = sub_afp["y_pred"].to_numpy(dtype=np.float64)
        p_g = sub_g["y_pred"].to_numpy(dtype=np.float64)
        h_keys = sub_rf["canonical_host_sha256"].to_numpy()
        g_keys = sub_rf["canonical_guest_sha256"].to_numpy()
        pair_keys = np.array([f"{h}|{g}" for h, g in zip(h_keys, g_keys)])

        n_total = len(y)
        u_hosts = np.unique(h_keys)
        u_guests = np.unique(g_keys)
        u_pairs = np.unique(pair_keys)

        guest_to_idx = {g: np.where(g_keys == g)[0] for g in u_guests}
        pair_to_idx = {p: np.where(pair_keys == p)[0] for p in u_pairs}
        host_to_idx = {h: np.where(h_keys == h)[0] for h in u_hosts}

        # Record uncalibrated & oracle baselines for PAIR_RF and AttentiveFP
        for mlabel, preds in [("PAIR_RF_raw", p_rf), ("AttentiveFP_raw", p_afp), ("guest_only_RF_raw", p_g)]:
            raw_r2 = std_r2(y, preds)
            raw_mae = float(np.mean(np.abs(y - preds)))
            off = float(np.mean(y - preds))
            or_off_r2 = std_r2(y, preds + off)
            b_or, a_or = np.polyfit(preds, y, 1)
            or_ols_r2 = std_r2(y, a_or + b_or * preds)
            out_rows.append(
                {
                    "family": fam,
                    "regime": "uncalibrated_and_oracle",
                    "k_labels": 0,
                    "method": mlabel,
                    "seed_evaluated": 0,
                    "n_family_records": n_total,
                    "n_canonical_hosts": len(u_hosts),
                    "n_canonical_guests": len(u_guests),
                    "n_canonical_pairs": len(u_pairs),
                    "n_draws_valid": 1,
                    "mean_test_n": float(n_total),
                    "mean_cal_hosts": 0.0,
                    "r2_mean": raw_r2,
                    "r2_median": raw_r2,
                    "r2_q25": raw_r2,
                    "r2_q75": raw_r2,
                    "r2_p_gt_0": float(raw_r2 > 0),
                    "mae_mean": raw_mae,
                    "mae_median": raw_mae,
                    "oracle_offset_r2": or_off_r2,
                    "oracle_ols_r2": or_ols_r2,
                    "raw_signed_offset": off,
                }
            )

        rf_off_or = std_r2(y, p_rf + float(np.mean(y - p_rf)))
        b_rf, a_rf = np.polyfit(p_rf, y, 1)
        rf_ols_or = std_r2(y, a_rf + b_rf * p_rf)
        afp_off_or = std_r2(y, p_afp + float(np.mean(y - p_afp)))
        b_afp, a_afp = np.polyfit(p_afp, y, 1)
        afp_ols_or = std_r2(y, a_afp + b_afp * p_afp)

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

                r2_store = {m: [] for m in methods}
                mae_store = {m: [] for m in methods}
                test_ns: list[int] = []
                cal_hosts_used: list[int] = []

                for _ in range(N_DRAWS):
                    if regime == "strict_guest_and_pair_disjoint":
                        sel_g = rng.choice(u_guests, size=k, replace=False)
                        cal_idx = np.array([int(rng.choice(guest_to_idx[g])) for g in sel_g], dtype=int)
                        sel_set = set(sel_g)
                        ev_mask = np.array([g not in sel_set for g in g_keys], dtype=bool)
                        n_ch = int(len(set(h_keys[cal_idx])))
                    elif regime == "strict_pair_disjoint":
                        sel_p = rng.choice(u_pairs, size=k, replace=False)
                        cal_idx = np.array([int(rng.choice(pair_to_idx[p])) for p in sel_p], dtype=int)
                        sel_set = set(sel_p)
                        ev_mask = np.array([p not in sel_set for p in pair_keys], dtype=bool)
                        n_ch = int(len(set(h_keys[cal_idx])))
                    else:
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
                    test_ns.append(len(ev_idx))
                    cal_hosts_used.append(n_ch)

                    # PAIR_RF + offset & OLS
                    prf_c, prf_e = p_rf[cal_idx], p_rf[ev_idx]
                    pred_rf_off = prf_e + float(np.mean(y_cal - prf_c))
                    r2_store["PAIR_RF_offset"].append(std_r2(y_ev, pred_rf_off))
                    mae_store["PAIR_RF_offset"].append(float(np.mean(np.abs(y_ev - pred_rf_off))))
                    if k >= 3 and np.std(prf_c) > 1e-6:
                        bf, af = np.polyfit(prf_c, y_cal, 1)
                        pred_rf_ols = af + bf * prf_e
                        r2_store["PAIR_RF_OLS"].append(std_r2(y_ev, pred_rf_ols))
                        mae_store["PAIR_RF_OLS"].append(float(np.mean(np.abs(y_ev - pred_rf_ols))))

                    # AttentiveFP + offset & OLS
                    paf_c, paf_e = p_afp[cal_idx], p_afp[ev_idx]
                    pred_af_off = paf_e + float(np.mean(y_cal - paf_c))
                    r2_store["AttentiveFP_offset"].append(std_r2(y_ev, pred_af_off))
                    mae_store["AttentiveFP_offset"].append(float(np.mean(np.abs(y_ev - pred_af_off))))
                    if k >= 3 and np.std(paf_c) > 1e-6:
                        bf, af = np.polyfit(paf_c, y_cal, 1)
                        pred_af_ols = af + bf * paf_e
                        r2_store["AttentiveFP_OLS"].append(std_r2(y_ev, pred_af_ols))
                        mae_store["AttentiveFP_OLS"].append(float(np.mean(np.abs(y_ev - pred_af_ols))))

                    # guest_only_RF + offset
                    pg_c, pg_e = p_g[cal_idx], p_g[ev_idx]
                    pred_g_off = pg_e + float(np.mean(y_cal - pg_c))
                    r2_store["guest_only_RF_offset"].append(std_r2(y_ev, pred_g_off))
                    mae_store["guest_only_RF_offset"].append(float(np.mean(np.abs(y_ev - pred_g_off))))

                    # Same-budget calibration-mean constant baseline
                    pred_const = np.full(len(ev_idx), float(np.mean(y_cal)), dtype=np.float64)
                    r2_store["cal_mean_constant"].append(std_r2(y_ev, pred_const))
                    mae_store["cal_mean_constant"].append(float(np.mean(np.abs(y_ev - pred_const))))

                for m in methods:
                    a_r2 = np.array(r2_store[m], dtype=np.float64)
                    a_mae = np.array(mae_store[m], dtype=np.float64)
                    if len(a_r2) == 0:
                        continue
                    or_o = afp_off_or if m.startswith("AttentiveFP") else rf_off_or
                    or_l = afp_ols_or if m.startswith("AttentiveFP") else rf_ols_or
                    raw_o = float(np.mean(y - (p_afp if m.startswith("AttentiveFP") else p_rf)))
                    out_rows.append(
                        {
                            "family": fam,
                            "regime": regime,
                            "k_labels": k,
                            "method": m,
                            "seed_evaluated": 0,
                            "n_family_records": n_total,
                            "n_canonical_hosts": len(u_hosts),
                            "n_canonical_guests": len(u_guests),
                            "n_canonical_pairs": len(u_pairs),
                            "n_draws_valid": int(len(a_r2)),
                            "mean_test_n": float(np.mean(test_ns)),
                            "mean_cal_hosts": float(np.mean(cal_hosts_used)),
                            "r2_mean": float(np.mean(a_r2)),
                            "r2_median": float(np.median(a_r2)),
                            "r2_q25": float(np.percentile(a_r2, 25)),
                            "r2_q75": float(np.percentile(a_r2, 75)),
                            "r2_p_gt_0": float(np.mean(a_r2 > 0)),
                            "mae_mean": float(np.mean(a_mae)),
                            "mae_median": float(np.median(a_mae)),
                            "oracle_offset_r2": or_o,
                            "oracle_ols_r2": or_l,
                            "raw_signed_offset": raw_o,
                        }
                    )

    out_df = pd.DataFrame(out_rows)
    out_path = RES_DIR / "few_shot_family_calibration_revised.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows) in {time.perf_counter()-t0:.2f}s", flush=True)

    print("\n=== CYCLODEXTRIN REVISED FEW-SHOT CALIBRATION (raw & k=10) ===")
    cd = out_df[(out_df["family"] == "cyclodextrin") & (out_df["k_labels"].isin([0, 10]))]
    print(
        cd[["regime", "k_labels", "method", "r2_median", "r2_q25", "r2_q75", "r2_p_gt_0", "mae_median"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
