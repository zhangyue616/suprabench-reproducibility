#!/usr/bin/env python3
"""Label-free few-shot calibration experimental design benchmark (Morgan Maximin,
predicted-affinity quantiles, and unit-slope ridge shrinkage across host-family holdouts).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REV_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_RES_DIR = REV_ROOT / "02_compute" / "results"
DEFAULT_SCRUB_ROOT = Path(
    os.environ.get(
        "SUPRABENCH_UPSTREAM_DIR",
        str(Path(__file__).resolve().parents[2]),
    )
)

SEED = 20261206
N_DRAWS = 2000
K_GRID = [3, 5, 10, 20]
FAMILIES = ["cyclodextrin", "cucurbituril", "calixarene"]


def std_r2(y: np.ndarray, p: np.ndarray) -> float:
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst <= 1e-12:
        return np.nan
    return 1.0 - float(np.sum((y - p) ** 2)) / sst


def select_guests_label_free(
    design: str,
    k: int,
    cand_guests: np.ndarray,
    guest_yhat: dict[str, float],
    guest_idx_map: dict[str, int],
    guest_sim: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_c = len(cand_guests)
    if n_c < k:
        raise ValueError(f"Candidate pool size {n_c} < k={k}")
    if design == "random":
        return rng.choice(cand_guests, size=k, replace=False)

    if design == "fp_maximin":
        g_int = np.array([guest_idx_map[g] for g in cand_guests], dtype=int)
        dist_sub = 1.0 - guest_sim[np.ix_(g_int, g_int)]
        chosen = [int(rng.integers(0, n_c))]
        min_d = dist_sub[chosen[0]].copy()
        min_d[chosen[0]] = -1.0
        for _ in range(1, k):
            top_val = float(np.max(min_d))
            ties = np.where(min_d >= top_val - 1e-6)[0]
            nxt = int(rng.choice(ties))
            chosen.append(nxt)
            min_d = np.minimum(min_d, dist_sub[nxt])
            min_d[chosen] = -1.0
        return cand_guests[np.array(chosen, dtype=int)]

    vals = np.array([guest_yhat[g] for g in cand_guests], dtype=np.float64)
    order = np.argsort(vals + rng.normal(0.0, 1e-9, size=n_c))
    sorted_g = cand_guests[order]

    if design == "yhat_quantile":
        bins = np.array_split(sorted_g, k)
        return np.array([rng.choice(b) for b in bins], dtype=cand_guests.dtype)

    if design == "yhat_ext_quant":
        lo_n = max(1, int(round(0.12 * n_c)))
        hi_n = max(1, int(round(0.12 * n_c)))
        if k == 2:
            return np.array([rng.choice(sorted_g[:lo_n]), rng.choice(sorted_g[-hi_n:])], dtype=cand_guests.dtype)
        picks = [rng.choice(sorted_g[:lo_n]), rng.choice(sorted_g[-hi_n:])]
        mid_pool = sorted_g[lo_n : n_c - hi_n]
        if len(mid_pool) >= k - 2:
            mid_bins = np.array_split(mid_pool, k - 2)
            picks.extend([rng.choice(b) for b in mid_bins])
        else:
            rem = [g for g in sorted_g if g not in set(picks)]
            picks.extend(rng.choice(np.array(rem), size=k - 2, replace=False).tolist())
        return np.array(picks, dtype=cand_guests.dtype)

    raise ValueError(f"Unknown design: {design}")


def fit_apply_cal(
    est: str, x_cal: np.ndarray, y_cal: np.ndarray, x_ev: np.ndarray, lam: float = 2.0
) -> tuple[np.ndarray, float]:
    if est == "offset":
        off = float(np.mean(y_cal - x_cal))
        return x_ev + off, 1.0
    xm = float(np.mean(x_cal))
    ym = float(np.mean(y_cal))
    dx = x_cal - xm
    dy = y_cal - ym
    sxx = float(np.sum(dx * dx))
    sxy = float(np.sum(dx * dy))
    if est == "ols":
        if sxx <= 1e-9:
            return x_ev + (ym - xm), 1.0
        beta = sxy / sxx
        alpha = ym - beta * xm
        return alpha + beta * x_ev, float(beta)
    if est == "ridge_slope1":
        beta = (sxy + lam * 1.0) / (sxx + lam)
        alpha = ym - beta * xm
        return alpha + beta * x_ev, float(beta)
    raise ValueError(f"Unknown estimator: {est}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-scrub-dir",
        type=Path,
        default=DEFAULT_SCRUB_ROOT,
        help="Path to repository root directory (or set SUPRABENCH_UPSTREAM_DIR).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RES_DIR,
        help="Directory containing predictions_revised_family.parquet and destination for calibration_design_benchmark.csv.",
    )
    args = parser.parse_args()
    scrub_root = args.upstream_scrub_dir.resolve()
    res_dir = args.results_dir.resolve()

    t0 = time.perf_counter()
    res_dir.mkdir(parents=True, exist_ok=True)

    pfam = pd.read_parquet(res_dir / "predictions_revised_family.parquet")
    tab = np.load(scrub_root / "data/canonical_cpu/features/tabular_features.npz")
    hc_folds = pd.read_csv(scrub_root / "data/canonical_cpu/folds/folds_host_canonical.csv")
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][["row_index", "canonical_guest_sha256"]]
        .drop_duplicates("row_index")
        .sort_values("row_index")
    )
    guest_index = tab["guest_index"].astype(int)
    guest_sim = tab["GuestSim"].astype(np.float32)
    cg_to_gidx: dict[str, int] = {}
    for r_i, cg in zip(row_keys["row_index"].values, row_keys["canonical_guest_sha256"].values):
        if cg not in cg_to_gidx:
            cg_to_gidx[cg] = int(guest_index[int(r_i)])

    df0 = pfam[pfam["seed"] == 0].copy()
    designs = ["random", "fp_maximin", "yhat_quantile", "yhat_ext_quant"]
    estimators = ["offset", "ols", "ridge_slope1"]
    models = ["AttentiveFP", "PAIR_RF"]

    rows_out = []
    for protocol in ["paired_split_pool", "full_pool_complement"]:
        for fam in FAMILIES:
            sf = df0[df0["family_display"] == fam]
            sub_map = {
                m: sf[sf["model"] == m].sort_values("row_index").reset_index(drop=True)
                for m in ["AttentiveFP", "PAIR_RF", "guest_only_RF"]
            }
            base_df = sub_map["PAIR_RF"]
            y = base_df["y_true"].to_numpy(dtype=np.float64)
            g_keys = base_df["canonical_guest_sha256"].to_numpy()
            u_guests = np.unique(g_keys)
            guest_rows = {g: np.where(g_keys == g)[0] for g in u_guests}

            preds_map = {m: sub_map[m]["y_pred"].to_numpy(dtype=np.float64) for m in sub_map}
            guest_mean_yhat = {
                m: {g: float(np.mean(preds_map[m][guest_rows[g]])) for g in u_guests}
                for m in models
            }

            for k in K_GRID:
                if protocol == "paired_split_pool" and len(u_guests) < 2 * k + 10:
                    continue
                if protocol == "full_pool_complement" and len(u_guests) <= k + 5:
                    continue

                rng = np.random.default_rng(SEED + k * 100 + len(fam))
                store: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {
                    (m, d, e): [] for m in models for d in designs for e in estimators
                }
                store[("cal_mean_constant", "random", "const")] = []
                store[("guest_only_RF", "random", "offset")] = []

                for _ in range(N_DRAWS):
                    if protocol == "paired_split_pool":
                        perm = rng.permutation(u_guests)
                        n_cand = len(u_guests) // 2
                        cand_g = perm[:n_cand]
                        ev_set = set(perm[n_cand:])
                        ev_idx = np.where(np.array([g in ev_set for g in g_keys]))[0]
                        y_ev = y[ev_idx]
                        if np.var(y_ev) <= 1e-12:
                            continue

                        rg = rng.choice(cand_g, size=k, replace=False)
                        rcal_idx = np.array([int(rng.choice(guest_rows[g])) for g in rg], dtype=int)
                        y_rcal = y[rcal_idx]
                        p_const = np.full(len(ev_idx), float(np.mean(y_rcal)))
                        store[("cal_mean_constant", "random", "const")].append(
                            (std_r2(y_ev, p_const), float(np.mean(np.abs(y_ev - p_const))), 0.0)
                        )
                        pg_c, pg_e = preds_map["guest_only_RF"][rcal_idx], preds_map["guest_only_RF"][ev_idx]
                        pg_cal = pg_e + float(np.mean(y_rcal - pg_c))
                        store[("guest_only_RF", "random", "offset")].append(
                            (std_r2(y_ev, pg_cal), float(np.mean(np.abs(y_ev - pg_cal))), 1.0)
                        )

                        for m in models:
                            pm = preds_map[m]
                            for d in designs:
                                sel_g = (
                                    rg
                                    if d == "random"
                                    else select_guests_label_free(
                                        d, k, cand_g, guest_mean_yhat[m], cg_to_gidx, guest_sim, rng
                                    )
                                )
                                cal_idx = np.array([int(rng.choice(guest_rows[g])) for g in sel_g], dtype=int)
                                x_c, y_c = pm[cal_idx], y[cal_idx]
                                x_e = pm[ev_idx]
                                for e in estimators:
                                    p_hat, beta = fit_apply_cal(e, x_c, y_c, x_e)
                                    store[(m, d, e)].append(
                                        (std_r2(y_ev, p_hat), float(np.mean(np.abs(y_ev - p_hat))), beta)
                                    )
                    else:
                        rg = rng.choice(u_guests, size=k, replace=False)
                        rcal_idx = np.array([int(rng.choice(guest_rows[g])) for g in rg], dtype=int)
                        rset = set(rg)
                        rev_idx = np.where(np.array([g not in rset for g in g_keys]))[0]
                        ry_ev = y[rev_idx]
                        ry_cal = y[rcal_idx]
                        p_const = np.full(len(rev_idx), float(np.mean(ry_cal)))
                        store[("cal_mean_constant", "random", "const")].append(
                            (std_r2(ry_ev, p_const), float(np.mean(np.abs(ry_ev - p_const))), 0.0)
                        )
                        pg_c, pg_e = preds_map["guest_only_RF"][rcal_idx], preds_map["guest_only_RF"][rev_idx]
                        pg_cal = pg_e + float(np.mean(ry_cal - pg_c))
                        store[("guest_only_RF", "random", "offset")].append(
                            (std_r2(ry_ev, pg_cal), float(np.mean(np.abs(ry_ev - pg_cal))), 1.0)
                        )
                        for m in models:
                            pm = preds_map[m]
                            for d in designs:
                                sel_g = (
                                    rg
                                    if d == "random"
                                    else select_guests_label_free(
                                        d, k, u_guests, guest_mean_yhat[m], cg_to_gidx, guest_sim, rng
                                    )
                                )
                                cal_idx = np.array([int(rng.choice(guest_rows[g])) for g in sel_g], dtype=int)
                                sset = set(sel_g)
                                ev_idx = np.where(np.array([g not in sset for g in g_keys]))[0]
                                y_ev = y[ev_idx]
                                x_c, y_c = pm[cal_idx], y[cal_idx]
                                x_e = pm[ev_idx]
                                for e in estimators:
                                    p_hat, beta = fit_apply_cal(e, x_c, y_c, x_e)
                                    store[(m, d, e)].append(
                                        (std_r2(y_ev, p_hat), float(np.mean(np.abs(y_ev - p_hat))), beta)
                                    )

                for (m, d, e), vals in store.items():
                    if not vals:
                        continue
                    arr = np.array(vals, dtype=np.float64)
                    r2s, maes, betas = arr[:, 0], arr[:, 1], arr[:, 2]
                    rows_out.append({
                        "protocol": protocol,
                        "family": fam,
                        "k_labels": k,
                        "model": m,
                        "design": d,
                        "estimator": e,
                        "n_draws": len(r2s),
                        "r2_median": float(np.median(r2s)),
                        "r2_p10": float(np.percentile(r2s, 10)),
                        "r2_q25": float(np.percentile(r2s, 25)),
                        "r2_q75": float(np.percentile(r2s, 75)),
                        "r2_p_gt_0": float(np.mean(r2s > 0)),
                        "mae_median": float(np.median(maes)),
                        "beta_median": float(np.median(betas)),
                        "beta_sd": float(np.std(betas)),
                    })

    out_csv = res_dir / "calibration_design_benchmark.csv"
    pd.DataFrame(rows_out).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(rows_out)} rows) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
