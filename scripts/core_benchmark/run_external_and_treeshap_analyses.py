#!/usr/bin/env python3
"""Reproduce thermodynamic scale regression, out-of-corpus OpenFF/SAMPL ITC validation,
exact 16-node Gauss-Legendre TreeSHAP + leaf-provenance audit, and tuned Table 3
curation/training-purge controls.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REV_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_RES_DIR = REV_ROOT / "02_compute" / "results"
DEFAULT_EXT_CSV = REV_ROOT / "02_compute" / "external_itc" / "external_itc_harmonized.csv"
DEFAULT_SCRUB_ROOT = Path(
    os.environ.get(
        "SUPRABENCH_UPSTREAM_DIR",
        str(Path(__file__).resolve().parents[2]),
    )
)
SEEDS = [0, 1, 2, 3, 4]


def std_r2(y, p) -> float:
    import numpy as np

    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if len(y) < 2 or sst <= 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((y - p) ** 2)) / sst


def safe_spearman(y, p) -> float:
    import numpy as np
    from scipy.stats import spearmanr

    if len(y) < 3 or np.std(y) <= 1e-12 or np.std(p) <= 1e-12:
        return float("nan")
    return float(spearmanr(y, p).statistic)


def greedy_balanced_group_bins(groups, k: int = 4):
    import numpy as np

    ug, cnts = np.unique(groups, return_counts=True)
    order = np.argsort(-cnts)
    bins = np.zeros(k, dtype=np.int64)
    g2b = {}
    for idx in order:
        b = int(np.argmin(bins))
        g2b[ug[idx]] = b
        bins[b] += int(cnts[idx])
    return np.array([g2b[g] for g in groups], dtype=np.int64)


def build_inner_splits(mode: str, tr, ch, cg, k: int = 4):
    if mode == "host_grouped":
        hb = greedy_balanced_group_bins(ch[tr], k)
        return [(tr[hb != b], tr[hb == b]) for b in range(k)]
    if mode == "double_cold":
        hb = greedy_balanced_group_bins(ch[tr], k)
        gb = greedy_balanced_group_bins(cg[tr], k)
        return [(tr[(hb != b) & (gb != b)], tr[(hb == b) & (gb == b)]) for b in range(k)]
    raise ValueError(mode)


def get_rf_grid():
    return [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 0.33, 0.6]
        for msl in [1, 2]
        for md in [None, 12]
    ]


def get_rf_lowdim_grid():
    return [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 1.0]
        for msl in [1, 3, 5]
        for md in [None, 8]
    ]


def exact_gauss_legendre_treeshap(rf_est, X_te):
    import numpy as np
    from numpy.polynomial.legendre import leggauss

    n_te, n_feat = X_te.shape
    gl_x, gl_w = leggauss(max(1, (n_feat + 1) // 2))
    t = 0.5 * (gl_x + 1.0)
    w = 0.5 * gl_w

    phi = np.zeros((n_te, n_feat), dtype=np.float64)
    base = 0.0

    for est in rf_est.estimators_:
        tr = est.tree_
        cl = tr.children_left
        cr = tr.children_right
        feat = tr.feature
        thr = tr.threshold
        wn = tr.weighted_n_node_samples
        val = tr.value[:, 0, 0]
        base += float(val[0])

        stack = [(0, [], [], [], {})]
        while stack:
            nd, f_list, lo_list, hi_list, z_map = stack.pop()
            if cl[nd] == -1:
                if not f_list:
                    continue
                vl = float(val[nd])
                fa = np.array(f_list, dtype=int)
                za = np.array([z_map[f] for f in f_list], dtype=np.float64)
                oa = ((X_te[:, fa] > np.array(lo_list)) & (X_te[:, fa] <= np.array(hi_list))).astype(np.float64)
                fac = oa[:, :, None] * t[None, None, :] + za[None, :, None] * (1.0 - t[None, None, :])
                prod_all = np.prod(fac, axis=1, keepdims=True)
                prod_excl = prod_all / fac
                integ = np.sum(prod_excl * w[None, None, :], axis=2)
                phi[:, fa] += vl * (oa - za[None, :]) * integ
            else:
                f = int(feat[nd])
                th = float(thr[nd])
                wl = float(wn[cl[nd]]) / float(wn[nd])
                wr = float(wn[cr[nd]]) / float(wn[nd])
                for ch_nd, w_br, is_l in [(cl[nd], wl, True), (cr[nd], wr, False)]:
                    zm = dict(z_map)
                    zm[f] = zm.get(f, 1.0) * w_br
                    if f in f_list:
                        idx = f_list.index(f)
                        nl = list(lo_list)
                        nh = list(hi_list)
                        if is_l:
                            nh[idx] = min(nh[idx], th)
                        else:
                            nl[idx] = max(nl[idx], th)
                        stack.append((ch_nd, f_list, nl, nh, zm))
                    else:
                        nl = list(lo_list) + ([-np.inf] if is_l else [th])
                        nh = list(hi_list) + ([th] if is_l else [np.inf])
                        stack.append((ch_nd, f_list + [f], nl, nh, zm))

    n_trees = float(len(rf_est.estimators_))
    return phi / n_trees, base / n_trees


def load_e1_memberships(scrub_root: Path) -> dict[str, list[int]]:
    e1_dir = scrub_root / "additional_analyses" / "original_run" / "results" / "e1_run_01"
    arms = ["baseline", "parent_purge", "random_purge_0", "random_purge_1", "random_purge_2"]
    out: dict[str, list[int]] = {}
    for b in range(12):
        for arm in arms:
            mpath = e1_dir / f"block_{b:02d}__{arm}" / "membership.json"
            mobj = json.loads(mpath.read_text(encoding="utf-8"))
            out[f"{b}__{arm}"] = [int(x) for x in mobj["train"]]
    return out


def run_cpu_stage(scrub_root: Path, res_dir: Path) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error

    t_cpu = time.perf_counter()
    res_dir.mkdir(parents=True, exist_ok=True)
    cond = pd.read_csv(scrub_root / "data/clean/suprabench_bap_clean_cond.csv")
    tab = np.load(scrub_root / "data/canonical_cpu/features/tabular_features.npz")
    schema = json.loads((scrub_root / "data/canonical_cpu/features/feature_schema.json").read_text(encoding="utf-8"))
    hc = pd.read_csv(scrub_root / "data/canonical_cpu/folds/folds_host_canonical.csv")
    rk = hc[hc["role"] == "test"][["row_index", "canonical_host_sha256", "canonical_guest_sha256"]].drop_duplicates("row_index").sort_values("row_index")
    ch = rk["canonical_host_sha256"].to_numpy()
    cg = rk["canonical_guest_sha256"].to_numpy()
    hpo_df = pd.read_csv(res_dir / "hpo_selected_configs.csv")

    def tune_refit_rf_cpu(X, y, tr, inner_splits, grid, inner_trees: int = 40, refit_seeds=None, outer_trees: int | None = None):
        rseeds = SEEDS if refit_seeds is None else refit_seeds

        def _eval_cfg(cfg):
            fast_cfg = {**cfg, "n_estimators": inner_trees}
            sse, ntot = 0.0, 0
            for it, iv in inner_splits:
                est = RandomForestRegressor(random_state=0, n_jobs=1, **fast_cfg).fit(X[it], y[it])
                pr = est.predict(X[iv])
                sse += float(np.sum((y[iv] - pr) ** 2))
                ntot += len(iv)
            return sse / max(ntot, 1), cfg

        with ThreadPoolExecutor(max_workers=2) as pool:
            scored = list(pool.map(_eval_cfg, grid))
        best_cfg = min(scored, key=lambda x: x[0])[1]
        out_cfg = best_cfg if outer_trees is None else {**best_cfg, "n_estimators": outer_trees}
        with ThreadPoolExecutor(max_workers=2) as pool:
            models = list(pool.map(lambda s: RandomForestRegressor(random_state=s, n_jobs=1, **out_cfg).fit(X[tr], y[tr]), rseeds))
        return best_cfg, models

    X_pair = tab["X_pair"].astype(np.float32)
    y = tab["y"].astype(np.float64)
    fams = cond["family"].to_numpy()
    pair_cols: list[str] = schema["feature_schema"]["pair_descriptor_columns"]

    idx_host_marg = list(range(0, 11))
    idx_guest_marg = list(range(11, 22))
    idx_rel_comp = [23, 25, 26, 28]

    def col_group(j: int) -> str:
        if j in idx_host_marg:
            return "host_marginal_11d"
        if j in idx_guest_marg:
            return "guest_marginal_11d"
        if j in idx_rel_comp:
            return "scale_free_complementarity_4d"
        return "host_scale_coupled_sums_6d"

    ablation_defs = {
        "PAIR_RF_32D_full": list(range(32)),
        "NoHostMarginal_RF_21D": list(range(11, 32)),
        "GuestPlusScaleFree_RF_15D": idx_guest_marg + idx_rel_comp,
        "ComplementarityOnly_RF_10D": list(range(22, 32)),
        "ScaleFreeCompOnly_RF_4D": idx_rel_comp,
        "guest_only_RF_11D": idx_guest_marg,
    }

    shap_rows, leaf_rows, ablation_rows = [], [], []
    for target_fam in ["cyclodextrin", "cucurbituril", "calixarene", "other"]:
        tr = np.where(fams != target_fam)[0]
        te = np.where(fams == target_fam)[0]
        fold_id = f"family_cold/{target_fam}"
        rf_cfg = json.loads(hpo_df[(hpo_df["fold_id"] == fold_id) & (hpo_df["model"] == "PAIR_RF")]["selected_config"].iloc[0])
        est = RandomForestRegressor(random_state=0, n_jobs=-1, **rf_cfg).fit(X_pair[tr], y[tr])
        y_pred = est.predict(X_pair[te])

        phi, base_val = exact_gauss_legendre_treeshap(est, X_pair[te])
        max_add_err = float(np.max(np.abs(np.sum(phi, axis=1) + base_val - y_pred)))
        if max_add_err >= 1e-10:
            raise RuntimeError(f"GL-16 TreeSHAP additivity error exceeded threshold: {max_add_err}")

        tr_min, tr_max = np.min(X_pair[tr], axis=0), np.max(X_pair[tr], axis=0)
        tr_p5, tr_p95 = np.percentile(X_pair[tr], 5, axis=0), np.percentile(X_pair[tr], 95, axis=0)
        mean_phi = np.mean(phi, axis=0)
        mean_abs_phi = np.mean(np.abs(phi), axis=0)

        for j, cname in enumerate(pair_cols):
            xj = X_pair[te, j]
            shap_rows.append({
                "heldout_family": target_fam,
                "n_test": len(te),
                "y_train_mean": float(np.mean(y[tr])),
                "y_test_mean": float(np.mean(y[te])),
                "pred_test_mean": float(np.mean(y_pred)),
                "tree_expected_base": base_val,
                "signed_offset_obs_minus_pred": float(np.mean(y[te] - y_pred)),
                "pred_minus_base_shift": float(np.mean(y_pred) - base_val),
                "max_shap_additivity_err": max_add_err,
                "feature_idx": j,
                "feature_name": cname,
                "feature_group": col_group(j),
                "mean_shap_contribution_to_pred": float(mean_phi[j]),
                "mean_abs_shap": float(mean_abs_phi[j]),
                "train_mean": float(np.mean(X_pair[tr, j])),
                "test_mean": float(np.mean(xj)),
                "frac_outside_train_minmax": float(np.mean((xj < tr_min[j]) | (xj > tr_max[j]))),
                "frac_outside_train_p5_p95": float(np.mean((xj < tr_p5[j]) | (xj > tr_p95[j]))),
            })

        tr_leaves = est.apply(X_pair[tr])
        te_leaves = est.apply(X_pair[te])
        tr_fams = fams[tr]
        u_tr_fams = np.unique(tr_fams)
        fam_weights = {uf: 0.0 for uf in u_tr_fams}
        total_w = 0.0
        for t_i in range(tr_leaves.shape[1]):
            tl = tr_leaves[:, t_i]
            ql = te_leaves[:, t_i]
            leaf_ids, q_cnts = np.unique(ql, return_counts=True)
            for lid, qc in zip(leaf_ids, q_cnts):
                m_tr = tl == lid
                n_in = int(np.sum(m_tr))
                if n_in == 0:
                    continue
                for uf in u_tr_fams:
                    c_uf = int(np.sum(tr_fams[m_tr] == uf))
                    if c_uf > 0:
                        fam_weights[uf] += float(qc) * (c_uf / n_in)
                total_w += float(qc)
        for uf in sorted(u_tr_fams):
            uf_rows = tr[tr_fams == uf]
            leaf_rows.append({
                "heldout_family": target_fam,
                "donor_train_family": uf,
                "leaf_weight_fraction": fam_weights[uf] / max(total_w, 1.0),
                "train_row_fraction": len(uf_rows) / len(tr),
                "enrichment_ratio": (fam_weights[uf] / max(total_w, 1.0)) / (len(uf_rows) / len(tr)),
                "donor_family_mean_y": float(np.mean(y[uf_rows])),
                "heldout_family_mean_y": float(np.mean(y[te])),
            })

        inner = build_inner_splits("host_grouped", tr, ch, cg, k=4)
        rf_grid = get_rf_grid()
        for ab_name, cols_idx in ablation_defs.items():
            X_sub = X_pair[:, cols_idx]
            grid_use = get_rf_lowdim_grid() if len(cols_idx) <= 6 else rf_grid
            _, models_sub = tune_refit_rf_cpu(X_sub, y, tr, inner, grid_use)
            r2s, maes, rhos, offs, mses = [], [], [], [], []
            for m_s in models_sub:
                pr = m_s.predict(X_sub[te])
                r2s.append(std_r2(y[te], pr))
                maes.append(float(mean_absolute_error(y[te], pr)))
                rhos.append(safe_spearman(y[te], pr))
                offs.append(float(np.mean(y[te] - pr)))
                mses.append(float(np.mean((y[te] - pr) ** 2)))
            ablation_rows.append({
                "heldout_family": target_fam,
                "ablation_model": ab_name,
                "n_features": len(cols_idx),
                "r2_mean": float(np.mean(r2s)),
                "r2_min": float(np.min(r2s)),
                "r2_max": float(np.max(r2s)),
                "mae_mean": float(np.mean(maes)),
                "spearman_mean": float(np.nanmean(rhos)),
                "signed_offset_mean": float(np.mean(offs)),
                "mse_bias_share_pct": 100.0 * (float(np.mean(offs)) ** 2) / max(float(np.mean(mses)), 1e-12),
            })

    pd.DataFrame(shap_rows).to_csv(res_dir / "treeshap_32d_family.csv", index=False)
    pd.DataFrame(leaf_rows).to_csv(res_dir / "rf_leaf_provenance.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(res_dir / "family_feature_ablations.csv", index=False)

    pcan = pd.read_parquet(res_dir / "predictions_revised_canonical.parquet")
    masks = pd.read_csv(scrub_root / "results/parent_identity_b1/stage_b/APPEARANCE_CLASSIFICATION_MASKS.csv", dtype=str, keep_default_na=False)
    masks = masks[masks["branch"] == "canonical"].copy()
    masks["row_index"] = masks["row_index"].astype(int)
    masks["keep"] = masks["protected_axis_retained"].str.lower().isin(["true", "1"])

    layers = [
        ("0_merges_strict_canonical", "v1_strict_exact"),
        ("44_merges_reviewed_nonconflict", "v2_reviewed_only_parent"),
        ("47_merges_all_operational", "v2_all_operational_parent"),
    ]
    tuned_nulls = ["sim_knn_tuned", "additive", "host_only_RF", "guest_only_RF", "cond_only_RF", "source_only_RF"]

    bracket_rows = []
    for split in ["host_cold", "guest_cold", "double_cold"]:
        psub = pcan[pcan["regime"] == split].copy()
        psub["mask_block_id"] = psub["fold_id"].str.replace("block_", "seed_", regex=False) if split == "double_cold" else psub["fold_id"]
        msub = masks[masks["split"] == split]
        for scen_label, layer_key in layers:
            lm = msub[msub["layer"] == layer_key][["block_id", "row_index", "keep"]].rename(columns={"block_id": "mask_block_id"})
            kept = psub.merge(lm, on=["mask_block_id", "row_index"], how="inner")
            kept = kept[kept["keep"]]
            for focus_model in ["PAIR_RF", "AttentiveFP"]:
                seed_r2, seed_null, seed_dm, seed_pos = [], [], [], []
                for s in SEEDS:
                    ks = kept[kept["seed"] == s]
                    if split != "double_cold":
                        mdf = ks[ks["model"] == focus_model]
                        mr2 = std_r2(mdf["y_true"].values, mdf["y_pred"].values)
                        nr2 = max(std_r2(ks[ks["model"] == nm]["y_true"].values, ks[ks["model"] == nm]["y_pred"].values) for nm in tuned_nulls)
                        seed_r2.append(mr2)
                        seed_null.append(nr2)
                        seed_dm.append(mr2 - nr2)
                        seed_pos.append(-1)
                    else:
                        blks = sorted(ks["mask_block_id"].unique())
                        br2, bnr2, bdm = [], [], []
                        for b in blks:
                            kb = ks[ks["mask_block_id"] == b]
                            mdf = kb[kb["model"] == focus_model]
                            mr2 = std_r2(mdf["y_true"].values, mdf["y_pred"].values)
                            nr2 = max(std_r2(kb[kb["model"] == nm]["y_true"].values, kb[kb["model"] == nm]["y_pred"].values) for nm in tuned_nulls)
                            br2.append(mr2)
                            bnr2.append(nr2)
                            bdm.append(mr2 - nr2)
                        seed_r2.append(float(np.mean(br2)))
                        seed_null.append(float(np.mean(bnr2)))
                        seed_dm.append(float(np.mean(bdm)))
                        seed_pos.append(int(sum(v > 0 for v in bdm)))
                n_apps = int(len(kept[(kept["seed"] == 0) & (kept["model"] == focus_model)]))
                bracket_rows.append({
                    "split": split,
                    "estimand": "equal_block_std_r2" if split == "double_cold" else "pooled_std_r2",
                    "scenario": scen_label,
                    "model": focus_model,
                    "n_test_appearances": n_apps,
                    "model_r2_mean": float(np.mean(seed_r2)),
                    "hardest_tuned_null_r2_mean": float(np.mean(seed_null)),
                    "margin_std_r2_mean": float(np.mean(seed_dm)),
                    "margin_std_r2_min": float(np.min(seed_dm)),
                    "margin_std_r2_max": float(np.max(seed_dm)),
                    "pos_blocks_min": int(min(seed_pos)),
                    "pos_blocks_max": int(max(seed_pos)),
                })
    pd.DataFrame(bracket_rows).to_csv(res_dir / "tuned_curation_bracketing_summary.csv", index=False)

    e1_mem = load_e1_memberships(scrub_root)
    p_dc0 = pcan[(pcan["regime"] == "double_cold") & (pcan["seed"] == 0) & (pcan["model"] == "PAIR_RF")]
    dc_test_map = {b: np.sort(p_dc0[p_dc0["fold_id"] == f"double_cold/seed_{b}"]["row_index"].to_numpy(dtype=int)) for b in range(12)}

    X_host = tab["X_host"].astype(np.float32)
    X_guest = tab["X_guest"].astype(np.float32)
    X_cond = tab["X_condition"].astype(np.float32)
    X_src = tab["X_source"].astype(np.float32)
    h_idx = tab["host_index"].astype(int)
    g_idx = tab["guest_index"].astype(int)
    HSim = tab["HostSim"].astype(np.float32)
    GSim = tab["GuestSim"].astype(np.float32)

    arms = ["baseline", "parent_purge", "random_purge_0", "random_purge_1", "random_purge_2"]
    purge_rows = []
    for b in range(12):
        te = dc_test_map[b]
        fid = f"double_cold/seed_{b}"
        f_prf = json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "PAIR_RF")]["selected_config"].iloc[0])
        f_hrf = json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "host_only_RF")]["selected_config"].iloc[0])
        f_grf = json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "guest_only_RF")]["selected_config"].iloc[0])
        f_crf = json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "cond_only_RF")]["selected_config"].iloc[0])
        f_srf = json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "source_only_RF")]["selected_config"].iloc[0])
        f_knn = int(json.loads(hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "sim_knn_tuned")]["selected_config"].iloc[0])["k"])

        for arm in arms:
            tr = np.array(e1_mem[f"{b}__{arm}"], dtype=int)
            if len(set(ch[tr]) & set(ch[te])) != 0 or len(set(cg[tr]) & set(cg[te])) != 0:
                raise RuntimeError(f"Double-cold entity overlap detected in block {b} arm {arm}")
            ybar = float(np.mean(y[tr]))

            def pred_knn(kv: int):
                cs = 0.5 * (HSim[np.ix_(h_idx[te], h_idx[tr])] + GSim[np.ix_(g_idx[te], g_idx[tr])])
                kk = min(kv, cs.shape[1])
                ti = np.argpartition(-cs, kk - 1, axis=1)[:, :kk]
                w = np.take_along_axis(cs, ti, axis=1) + 1e-6
                return np.sum(w * y[tr][ti], axis=1) / np.sum(w, axis=1)

            e1_seeds = [0, 1, 2]
            pkt_fix = pred_knn(f_knn)
            pk5 = pred_knn(5)
            fix_preds = {}
            c_prf = {**f_prf, "n_estimators": 200}
            c_hrf = {**f_hrf, "n_estimators": 200}
            c_grf = {**f_grf, "n_estimators": 200}
            c_crf = {**f_crf, "n_estimators": 100}
            c_srf = {**f_srf, "n_estimators": 100}
            for s in e1_seeds:
                pp = RandomForestRegressor(random_state=s, n_jobs=2, **c_prf).fit(X_pair[tr], y[tr]).predict(X_pair[te])
                ph = RandomForestRegressor(random_state=s, n_jobs=2, **c_hrf).fit(X_host[tr], y[tr]).predict(X_host[te])
                pg = RandomForestRegressor(random_state=s, n_jobs=2, **c_grf).fit(X_guest[tr], y[tr]).predict(X_guest[te])
                pc = RandomForestRegressor(random_state=s, n_jobs=2, **c_crf).fit(X_cond[tr], y[tr]).predict(X_cond[te])
                ps = RandomForestRegressor(random_state=s, n_jobs=2, **c_srf).fit(X_src[tr], y[tr]).predict(X_src[te])
                pa = ph + pg - ybar
                fix_preds[s] = (pp, ph, pg, pc, ps, pa)
                r2p = std_r2(y[te], pp)
                bn = max(std_r2(y[te], x) for x in [pkt_fix, pa, ph, pg, pc, ps])
                purge_rows.append({
                    "mode": "fixed_block_tuned_hpo",
                    "block": b,
                    "arm": arm,
                    "seed": s,
                    "n_train": len(tr),
                    "PAIR_RF_r2": r2p,
                    "best_null_tuned_r2": bn,
                    "margin_tuned_r2": r2p - bn,
                    "additive_r2": std_r2(y[te], pa),
                    "sim_knn_tuned_r2": std_r2(y[te], pkt_fix),
                    "sim_knn_k5_r2": std_r2(y[te], pk5),
                })

            if arm == "baseline":
                for s in e1_seeds:
                    pp, ph, pg, pc, ps, pa = fix_preds[s]
                    r2p = std_r2(y[te], pp)
                    bn = max(std_r2(y[te], x) for x in [pkt_fix, pa, ph, pg, pc, ps])
                    purge_rows.append({
                        "mode": "retuned_per_arm_hpo",
                        "block": b,
                        "arm": arm,
                        "seed": s,
                        "n_train": len(tr),
                        "PAIR_RF_r2": r2p,
                        "best_null_tuned_r2": bn,
                        "margin_tuned_r2": r2p - bn,
                        "additive_r2": std_r2(y[te], pa),
                        "sim_knn_tuned_r2": std_r2(y[te], pkt_fix),
                        "sim_knn_k5_r2": std_r2(y[te], pk5),
                    })
            elif arm in ("parent_purge", "random_purge_0"):
                fast_pair_grid = [
                    {"n_estimators": 200, "max_depth": md, "max_features": mf, "min_samples_leaf": msl}
                    for md in [12, None]
                    for mf in ["sqrt", 0.33, 0.6]
                    for msl in [1, 2]
                ]
                fast_low_grid = [
                    {"n_estimators": 200, "max_depth": md, "max_features": mf, "min_samples_leaf": msl}
                    for md in [12, None]
                    for mf in ["sqrt", 0.6]
                    for msl in [1, 2]
                ]
                inner = build_inner_splits("double_cold", tr, ch, cg, k=4)
                _, m_prf = tune_refit_rf_cpu(X_pair, y, tr, inner, fast_pair_grid, inner_trees=25, refit_seeds=e1_seeds, outer_trees=200)
                _, m_hrf = tune_refit_rf_cpu(X_host, y, tr, inner, fast_low_grid, inner_trees=25, refit_seeds=e1_seeds, outer_trees=200)
                _, m_grf = tune_refit_rf_cpu(X_guest, y, tr, inner, fast_low_grid, inner_trees=25, refit_seeds=e1_seeds, outer_trees=200)
                best_k, best_km = 5, 1e18
                for ck in [1, 3, 5, 10, 15]:
                    sse, nv = 0.0, 0
                    for it, iv in inner:
                        cs = 0.5 * (HSim[np.ix_(h_idx[iv], h_idx[it])] + GSim[np.ix_(g_idx[iv], g_idx[it])])
                        kk = min(ck, cs.shape[1])
                        ti = np.argpartition(-cs, kk - 1, axis=1)[:, :kk]
                        w = np.take_along_axis(cs, ti, axis=1) + 1e-6
                        pr = np.sum(w * y[it][ti], axis=1) / np.sum(w, axis=1)
                        sse += float(np.sum((y[iv] - pr) ** 2))
                        nv += len(iv)
                    if sse / max(nv, 1) < best_km:
                        best_km, best_k = sse / max(nv, 1), ck
                pkt_re = pred_knn(best_k)
                for s_i, s in enumerate(e1_seeds):
                    pp = m_prf[s_i].predict(X_pair[te])
                    ph = m_hrf[s_i].predict(X_host[te])
                    pg = m_grf[s_i].predict(X_guest[te])
                    _, _, _, pc, ps, _ = fix_preds[s]
                    pa = ph + pg - ybar
                    r2p = std_r2(y[te], pp)
                    bn = max(std_r2(y[te], x) for x in [pkt_re, pa, ph, pg, pc, ps])
                    purge_rows.append({
                        "mode": "retuned_per_arm_hpo",
                        "block": b,
                        "arm": arm,
                        "seed": s,
                        "n_train": len(tr),
                        "PAIR_RF_r2": r2p,
                        "best_null_tuned_r2": bn,
                        "margin_tuned_r2": r2p - bn,
                        "additive_r2": std_r2(y[te], pa),
                        "sim_knn_tuned_r2": std_r2(y[te], pkt_re),
                        "sim_knn_k5_r2": std_r2(y[te], pk5),
                    })

    pb_df = pd.DataFrame(purge_rows)
    pb_df.to_csv(res_dir / "tuned_e1_purge_blocks.csv", index=False)

    arm_summ = []
    for mode in ["fixed_block_tuned_hpo", "retuned_per_arm_hpo"]:
        for arm in arms:
            sub = pb_df[(pb_df["mode"] == mode) & (pb_df["arm"] == arm)]
            if len(sub) == 0:
                continue
            seq = sub.groupby("seed").agg(
                n_train=("n_train", "mean"),
                pair_r2=("PAIR_RF_r2", "mean"),
                null_r2=("best_null_tuned_r2", "mean"),
                margin=("margin_tuned_r2", "mean"),
                pos_blks=("margin_tuned_r2", lambda x: int(np.sum(x > 0))),
                add_r2=("additive_r2", "mean"),
                knn_r2=("sim_knn_tuned_r2", "mean"),
            )
            arm_summ.append({
                "mode": mode,
                "arm": arm,
                "mean_n_train": float(seq["n_train"].iloc[0]),
                "PAIR_RF_eq_r2_mean": float(seq["pair_r2"].mean()),
                "hardest_tuned_null_eq_r2_mean": float(seq["null_r2"].mean()),
                "margin_tuned_eq_r2_mean": float(seq["margin"].mean()),
                "margin_tuned_eq_r2_min": float(seq["margin"].min()),
                "margin_tuned_eq_r2_max": float(seq["margin"].max()),
                "pos_blocks_min": int(seq["pos_blks"].min()),
                "pos_blocks_max": int(seq["pos_blks"].max()),
                "additive_eq_r2_mean": float(seq["add_r2"].mean()),
                "sim_knn_tuned_eq_r2_mean": float(seq["knn_r2"].mean()),
            })
    pd.DataFrame(arm_summ).to_csv(res_dir / "tuned_e1_purge_summary.csv", index=False)
    print(f"[STAGE CPU COMPLETE in {time.perf_counter()-t_cpu:.1f}s]", flush=True)


def run_gpu_stage(scrub_root: Path, res_dir: Path, ext_csv: Path) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from scipy.stats import linregress
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import HuberRegressor
    from sklearn.metrics import mean_absolute_error
    from torch_geometric.nn import AttentiveFP, GINEConv, global_mean_pool

    RDLogger.DisableLog("rdApp.*")
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_gpu = time.perf_counter()
    res_dir.mkdir(parents=True, exist_ok=True)

    DESC_FNS = [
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
    ELEMS = [6, 7, 8, 16, 15, 9, 17, 35, 53, 11, 5, 14, 1, 3, 19, 20, 30, 64]
    BT = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}

    def dvec(s: str):
        m = Chem.MolFromSmiles(s)
        if m is None:
            raise ValueError(f"Invalid SMILES: {s}")
        return np.array([float(fn(m)) for _, fn in DESC_FNS], dtype=np.float32)

    def sdiv(a, b):
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)

    def build_pair_features(h_smi, g_smi):
        H = np.vstack([dvec(s) for s in h_smi]).astype(np.float32)
        G = np.vstack([dvec(s) for s in g_smi]).astype(np.float32)
        P = np.column_stack([
            H[:, 0] + G[:, 0],
            sdiv(G[:, 0], H[:, 0]),
            H[:, 9] - G[:, 9],
            sdiv(G[:, 9], H[:, 9]),
            H[:, 10] * G[:, 10],
            H[:, 10] + G[:, 10],
            np.abs(H[:, 2] - G[:, 2]),
            H[:, 3] + G[:, 4],
            H[:, 4] + G[:, 3],
            H[:, 1] + G[:, 1],
        ]).astype(np.float32)
        h_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in h_smi]
        g_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in g_smi]
        return np.hstack([H, G, P]).astype(np.float32), H, G, h_fps, g_fps

    def onehot(x, allowed):
        v = [0.0] * (len(allowed) + 1)
        v[allowed.index(x) if x in allowed else -1] = 1.0
        return v

    def atomf(a):
        return (
            onehot(a.GetAtomicNum(), ELEMS)
            + onehot(min(a.GetDegree(), 6), list(range(7)))
            + onehot(int(np.clip(a.GetFormalCharge(), -2, 2)), [-2, -1, 0, 1, 2])
            + onehot(str(a.GetHybridization()), ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2"])
            + [float(a.GetIsAromatic()), float(a.IsInRing())]
            + onehot(min(a.GetTotalNumHs(), 4), list(range(5)))
        )

    def bondf(b):
        v = [0.0, 0.0, 0.0, 0.0]
        v[BT.get(b.GetBondType(), 0)] = 1.0
        return v + [float(b.GetIsConjugated()), float(b.IsInRing())]

    def pack_graphs_gpu(smiles_list):
        xs, eis, eas, n_ptr, e_ptr = [], [], [], [0], [0]
        for s in smiles_list:
            m = Chem.MolFromSmiles(s)
            x = torch.tensor([atomf(a) for a in m.GetAtoms()], dtype=torch.float32)
            ei, ea = [[], []], []
            for b in m.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                f = bondf(b)
                ei[0] += [i, j]
                ei[1] += [j, i]
                ea += [f, f]
            ei_t = torch.tensor(ei, dtype=torch.long) if ea else torch.zeros((2, 0), dtype=torch.long)
            ea_t = torch.tensor(ea, dtype=torch.float32) if ea else torch.zeros((0, 6), dtype=torch.float32)
            xs.append(x)
            eis.append(ei_t)
            eas.append(ea_t)
            n_ptr.append(n_ptr[-1] + int(x.shape[0]))
            e_ptr.append(e_ptr[-1] + int(ei_t.shape[1]))
        return {
            "x": torch.cat(xs, dim=0).to(DEV),
            "edge_index": torch.cat(eis, dim=1).to(DEV) if sum(t.shape[1] for t in eis) > 0 else torch.zeros((2, 0), dtype=torch.long, device=DEV),
            "edge_attr": torch.cat(eas, dim=0).to(DEV) if sum(t.shape[0] for t in eas) > 0 else torch.zeros((0, 6), dtype=torch.float32, device=DEV),
            "node_ptr": torch.tensor(n_ptr, dtype=torch.long, device=DEV),
            "edge_ptr": torch.tensor(e_ptr, dtype=torch.long, device=DEV),
        }

    def slice_packed_gpu(packed, u_ids_t):
        ns, ne = packed["node_ptr"][u_ids_t], packed["node_ptr"][u_ids_t + 1]
        nc = ne - ns
        tot_n = int(nc.sum().item())
        no = torch.cumsum(nc, 0) - nc
        bv = torch.repeat_interleave(torch.arange(len(u_ids_t), device=DEV), nc)
        lnp = torch.arange(tot_n, device=DEV) - torch.repeat_interleave(no, nc)
        x = packed["x"][torch.repeat_interleave(ns, nc) + lnp]
        es, ee = packed["edge_ptr"][u_ids_t], packed["edge_ptr"][u_ids_t + 1]
        ec = ee - es
        tot_e = int(ec.sum().item())
        if tot_e == 0:
            return x, torch.zeros((2, 0), dtype=torch.long, device=DEV), torch.zeros((0, 6), dtype=torch.float32, device=DEV), bv
        eo = torch.cumsum(ec, 0) - ec
        lep = torch.arange(tot_e, device=DEV) - torch.repeat_interleave(eo, ec)
        oei = torch.repeat_interleave(es, ec) + lep
        ens = torch.repeat_interleave(no, ec)
        return x, packed["edge_index"][:, oei] + ens.unsqueeze(0), packed["edge_attr"][oei], bv

    class GINEEnc(nn.Module):
        def __init__(self, d=128, drop=0.1):
            super().__init__()
            self.lin0 = nn.Linear(48, d)
            self.convs = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d)), edge_dim=6) for _ in range(3)])
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
            self.drop = nn.Dropout(drop)

        def forward(self, x, ei, ea, b):
            h = self.lin0(x)
            for conv, norm in zip(self.convs, self.norms):
                h = self.drop(torch.relu(norm(conv(h, ei, ea))))
            return global_mean_pool(h, b)

    class AFPEnc(nn.Module):
        def __init__(self, d=128, drop=0.1):
            super().__init__()
            self.afp = AttentiveFP(in_channels=48, hidden_channels=d, out_channels=d, edge_dim=6, num_layers=3, num_timesteps=2, dropout=drop)

        def forward(self, x, ei, ea, b):
            return self.afp(x, ei, ea, b)

    class InductivePairNet(nn.Module):
        def __init__(self, arch, d=128, drop=0.1):
            super().__init__()
            self.host_enc = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.guest_enc = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.head = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, 1))

        def forward(self, hp, hi, gp, gi):
            he = self.host_enc(*hp)[hi]
            ge = self.guest_enc(*gp)[gi]
            return self.head(torch.cat([he, ge, he * ge, (he - ge).abs()], dim=1)).squeeze(1)

    cond = pd.read_csv(scrub_root / "data/clean/suprabench_bap_clean_cond.csv")
    tab = np.load(scrub_root / "data/canonical_cpu/features/tabular_features.npz")
    hc = pd.read_csv(scrub_root / "data/canonical_cpu/folds/folds_host_canonical.csv")
    rk = hc[hc["role"] == "test"][["row_index", "canonical_host_sha256", "canonical_guest_sha256"]].drop_duplicates("row_index").sort_values("row_index")
    ch = rk["canonical_host_sha256"].to_numpy()
    cg = rk["canonical_guest_sha256"].to_numpy()
    hpo_df = pd.read_csv(res_dir / "hpo_selected_configs.csv")
    ext_all = pd.read_csv(ext_csv)
    ext = ext_all[~ext_all["is_repackaged_sampl6_9"].astype(bool)].copy().reset_index(drop=True)

    scale_rows = []
    for sub_name, mask in [
        ("exact_op_parent_itc", ext["sb_overlap_op_parent_pair"].astype(bool) & (ext["assay_technique"] == "ITC")),
        ("leakproof_chem_equiv_all", ext["sb_overlap_chem_equiv_pair"].astype(bool)),
        ("leakproof_chem_equiv_strict_itc", ext["sb_overlap_chem_equiv_pair"].astype(bool) & (ext["assay_technique"] == "ITC")),
        ("leakproof_low_buffer_delta_le_0.25", ext["sb_overlap_chem_equiv_pair"].astype(bool) & ((ext["sb_matched_y_chem_equiv"] - ext["log10_Ka_std"]).abs() <= 0.25)),
    ]:
        sub = ext[mask].copy()
        y_sb = sub["sb_matched_y_op_parent"].to_numpy(dtype=np.float64) if "exact_op_parent" in sub_name else sub["sb_matched_y_chem_equiv"].to_numpy(dtype=np.float64)
        for cand_scale, col in [("log10_Ka_M_inv", "log10_Ka_std"), ("ln_Ka_M_inv", "ln_Ka_std"), ("neg_dG_kcal_mol", "dG_kcal_mol")]:
            x = -sub[col].to_numpy(dtype=np.float64) if cand_scale == "neg_dG_kcal_mol" else sub[col].to_numpy(dtype=np.float64)
            lr = linregress(x, y_sb)
            hub = HuberRegressor().fit(x.reshape(-1, 1), y_sb)
            diff = np.abs(y_sb - x)
            scale_rows.append({
                "subset": sub_name,
                "n_pairs": len(sub),
                "candidate_scale": cand_scale,
                "pearson_r": float(lr.rvalue),
                "ols_slope_y_on_scale": float(lr.slope),
                "ols_slope_se": float(lr.stderr),
                "ols_intercept": float(lr.intercept),
                "huber_slope": float(hub.coef_[0]),
                "huber_intercept": float(hub.intercept_),
                "identity_r2": std_r2(y_sb, x),
                "identity_mae": float(np.mean(diff)),
                "identity_median_abs_err": float(np.median(diff)),
                "frac_within_0.05_units": float(np.mean(diff <= 0.05)),
            })
    pd.DataFrame(scale_rows).to_csv(res_dir / "thermodynamic_scale_proof.csv", index=False)

    sb_h_smi = cond["host_smiles"].tolist()
    sb_g_smi = cond["guest_smiles"].tolist()
    y_sb_all = tab["y"].astype(np.float64)
    y_gpu = torch.tensor(y_sb_all, dtype=torch.float32, device=DEV)
    X_pair_sb, X_host_sb, X_guest_sb = tab["X_pair"].astype(np.float32), tab["X_host"].astype(np.float32), tab["X_guest"].astype(np.float32)

    u_hsb, row_hidx = np.unique(sb_h_smi, return_inverse=True)
    u_gsb, row_gidx = np.unique(sb_g_smi, return_inverse=True)
    hp_sb = pack_graphs_gpu(list(u_hsb))
    gp_sb = pack_graphs_gpu(list(u_gsb))
    row_hidx_t = torch.tensor(row_hidx, dtype=torch.long, device=DEV)
    row_gidx_t = torch.tensor(row_gidx, dtype=torch.long, device=DEV)
    sb_h_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in u_hsb]
    sb_g_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in u_gsb]

    ext_h_smi, ext_g_smi = ext["host_smiles"].tolist(), ext["guest_smiles"].tolist()
    X_pair_ext, X_host_ext, X_guest_ext, ext_h_fps, ext_g_fps = build_pair_features(ext_h_smi, ext_g_smi)
    y_ext = ext["log10_Ka_std"].to_numpy(dtype=np.float64)
    ext_h_sim_u = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_h_fps), dtype=np.float32) for fp in ext_h_fps])
    ext_g_sim_u = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_g_fps), dtype=np.float32) for fp in ext_g_fps])

    uh_ext, hi_ext = np.unique(ext_h_smi, return_inverse=True)
    ug_ext, gi_ext = np.unique(ext_g_smi, return_inverse=True)
    hp_ext = slice_packed_gpu(pack_graphs_gpu(list(uh_ext)), torch.arange(len(uh_ext), dtype=torch.long, device=DEV))
    gp_ext = slice_packed_gpu(pack_graphs_gpu(list(ug_ext)), torch.arange(len(ug_ext), dtype=torch.long, device=DEV))
    hi_ext_t = torch.tensor(hi_ext, dtype=torch.long, device=DEV)
    gi_ext_t = torch.tensor(gi_ext, dtype=torch.long, device=DEV)

    def lookup_frozen(fold_id, mname):
        if not fold_id:
            return None
        sub = hpo_df[(hpo_df["fold_id"] == fold_id) & (hpo_df["model"] == mname)]
        if len(sub) == 0:
            return None
        c = json.loads(sub["selected_config"].iloc[0])
        ep = int(sub["selected_epochs"].iloc[0])
        if mname in ("AttentiveFP", "GINE"):
            return ({"d": int(c.get("hidden_dim", c.get("d"))), "lr": float(c["lr"]), "drop": float(c.get("dropout", c.get("drop")))}, ep)
        return c

    def fit_gnn_fast(arch, tr, inner, fixed_ce):
        max_ep, patience, warmup, batch_sz = 100, 16, 14, 256
        if fixed_ce is not None:
            best_cfg, best_ep = fixed_ce
        else:
            grid = [{"d": d, "lr": lr, "drop": dr} for d in [64, 128] for lr in [5e-4, 1.5e-3, 3e-3] for dr in [0.1, 0.25]]
            eval_packs = []
            for it, iv in inner:
                ivt = torch.tensor(iv, dtype=torch.long, device=DEV)
                uh, hi = torch.unique(row_hidx_t[ivt], sorted=True, return_inverse=True)
                ug, gi = torch.unique(row_gidx_t[ivt], sorted=True, return_inverse=True)
                eval_packs.append((it, iv, slice_packed_gpu(hp_sb, uh), hi, slice_packed_gpu(gp_sb, ug), gi))
            n_val_tot = sum(len(iv) for _, iv in inner)
            best_mse, best_cfg, best_ep = 1e18, grid[0], 35
            for cfg in grid:
                folds_state = []
                for fi, (it, iv, hp_v, hi_v, gp_v, gi_v) in enumerate(eval_packs):
                    torch.manual_seed(100 + fi)
                    rng = np.random.RandomState(100 + fi)
                    mu, sd = float(np.mean(y_sb_all[it])), float(np.std(y_sb_all[it])) + 1e-6
                    net = InductivePairNet(arch, cfg["d"], cfg["drop"]).to(DEV)
                    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=1e-5)
                    folds_state.append((it, torch.tensor(it, dtype=torch.long, device=DEV), iv, hp_v, hi_v, gp_v, gi_v, rng, mu, sd, net, opt, sch))

                best_c_mse = 1e18
                best_c_ep = warmup + 1
                wait = 0
                for ep in range(max_ep):
                    sse_ep = 0.0
                    for it, it_t, iv, hp_v, hi_v, gp_v, gi_v, rng, mu, sd, net, opt, sch in folds_state:
                        net.train()
                        perm = torch.tensor(rng.permutation(len(it)), dtype=torch.long, device=DEV)
                        for st in range(0, len(it), batch_sz):
                            bt = it_t[perm[st : st + batch_sz]]
                            uh, hi = torch.unique(row_hidx_t[bt], sorted=True, return_inverse=True)
                            ug, gi = torch.unique(row_gidx_t[bt], sorted=True, return_inverse=True)
                            yt = (y_gpu[bt] - mu) / sd
                            opt.zero_grad()
                            pr = net(slice_packed_gpu(hp_sb, uh), hi, slice_packed_gpu(gp_sb, ug), gi)
                            loss = ((pr - yt) ** 2).mean()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                            opt.step()
                        sch.step()
                        net.eval()
                        with torch.no_grad():
                            vp = (net(hp_v, hi_v, gp_v, gi_v) * sd + mu).cpu().numpy()
                        sse_ep += float(np.sum((y_sb_all[iv] - vp) ** 2))
                    mse_ep = sse_ep / max(n_val_tot, 1)
                    if ep >= warmup:
                        if mse_ep < best_c_mse - 1e-5:
                            best_c_mse = mse_ep
                            best_c_ep = ep + 1
                            wait = 0
                        else:
                            wait += 1
                            if wait >= patience:
                                break
                if best_c_mse < best_mse:
                    best_mse, best_cfg, best_ep = best_c_mse, cfg, best_c_ep

        preds_5 = []
        tr_t = torch.tensor(tr, dtype=torch.long, device=DEV)
        for s in SEEDS:
            torch.manual_seed(s)
            rng = np.random.RandomState(s)
            mu, sd = float(np.mean(y_sb_all[tr])), float(np.std(y_sb_all[tr])) + 1e-6
            net = InductivePairNet(arch, best_cfg["d"], best_cfg["drop"]).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=best_cfg["lr"], weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=1e-5)
            for _ in range(best_ep):
                net.train()
                perm = torch.tensor(rng.permutation(len(tr)), dtype=torch.long, device=DEV)
                for st in range(0, len(tr), batch_sz):
                    bt = tr_t[perm[st : st + batch_sz]]
                    uh, hi = torch.unique(row_hidx_t[bt], sorted=True, return_inverse=True)
                    ug, gi = torch.unique(row_gidx_t[bt], sorted=True, return_inverse=True)
                    yt = (y_gpu[bt] - mu) / sd
                    opt.zero_grad()
                    pr = net(slice_packed_gpu(hp_sb, uh), hi, slice_packed_gpu(gp_sb, ug), gi)
                    loss = ((pr - yt) ** 2).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                sch.step()
            net.eval()
            with torch.no_grad():
                preds_5.append((net(hp_ext, hi_ext_t, gp_ext, gi_ext_t) * sd + mu).cpu().numpy().astype(np.float64))
        return best_cfg, best_ep, np.vstack(preds_5)

    def eval_ext_regime(tr, ffid=None):
        inner = build_inner_splits("host_grouped", tr, ch, cg, k=4)
        rf_grid = get_rf_grid()

        def rf_single(mname, X_sb, X_ex):
            fc = lookup_frozen(ffid, mname)
            if fc is None:
                cand_grid = get_rf_lowdim_grid() if X_sb.shape[1] <= 15 else rf_grid
                bm, bc = 1e18, cand_grid[0]
                for c in cand_grid:
                    sse, nv = 0.0, 0
                    for it, iv in inner:
                        pr = RandomForestRegressor(random_state=0, n_jobs=1, **{**c, "n_estimators": 60}).fit(X_sb[it], y_sb_all[it]).predict(X_sb[iv])
                        sse += float(np.sum((y_sb_all[iv] - pr) ** 2))
                        nv += len(iv)
                    if sse / max(nv, 1) < bm:
                        bm, bc = sse / max(nv, 1), c
                fc = bc
            return np.vstack([RandomForestRegressor(random_state=s, n_jobs=1, **fc).fit(X_sb[tr], y_sb_all[tr]).predict(X_ex) for s in SEEDS])

        p_dict = {
            "PAIR_RF": rf_single("PAIR_RF", X_pair_sb, X_pair_ext),
            "host_only_RF": rf_single("host_only_RF", X_host_sb, X_host_ext),
            "guest_only_RF": rf_single("guest_only_RF", X_guest_sb, X_guest_ext),
        }
        ym = float(np.mean(y_sb_all[tr]))
        p_dict["additive"] = p_dict["host_only_RF"] + p_dict["guest_only_RF"] - ym
        p_dict["train_mean_const"] = np.full((len(SEEDS), len(ext)), ym, dtype=np.float64)

        fk = lookup_frozen(ffid, "sim_knn_tuned")
        if fk is not None:
            best_k = int(fk["k"])
        else:
            best_k, bkm = 5, 1e18
            for ck in [1, 3, 5, 10, 15]:
                sse, nv = 0.0, 0
                for it, iv in inner:
                    cs = 0.5 * (tab["HostSim"][np.ix_(tab["host_index"][iv], tab["host_index"][it])] + tab["GuestSim"][np.ix_(tab["guest_index"][iv], tab["guest_index"][it])])
                    kk = min(ck, cs.shape[1])
                    ti = np.argpartition(-cs, kk - 1, axis=1)[:, :kk]
                    w = np.take_along_axis(cs, ti, axis=1) + 1e-6
                    pr = np.sum(w * y_sb_all[it][ti], axis=1) / np.sum(w, axis=1)
                    sse += float(np.sum((y_sb_all[iv] - pr) ** 2))
                    nv += len(iv)
                if sse / max(nv, 1) < bkm:
                    bkm, best_k = sse / max(nv, 1), ck

        csim_ext = 0.5 * (ext_h_sim_u[:, row_hidx[tr]] + ext_g_sim_u[:, row_gidx[tr]])
        for mn, kv in [("sim_knn_k5", 5), ("sim_knn_tuned", best_k)]:
            kk = min(kv, csim_ext.shape[1])
            ti = np.argpartition(-csim_ext, kk - 1, axis=1)[:, :kk]
            w = np.take_along_axis(csim_ext, ti, axis=1) + 1e-6
            p_dict[mn] = np.tile(np.sum(w * y_sb_all[tr][ti], axis=1) / np.sum(w, axis=1), (len(SEEDS), 1))

        _, _, p_dict["AttentiveFP"] = fit_gnn_fast("AttentiveFP", tr, inner, lookup_frozen(ffid, "AttentiveFP"))
        _, _, p_dict["GINE"] = fit_gnn_fast("GINE", tr, inner, lookup_frozen(ffid, "GINE"))
        return p_dict

    preds_full = eval_ext_regime(np.arange(len(cond)), None)
    preds_nocd = eval_ext_regime(np.where(cond["family"].values != "cyclodextrin")[0], "family_cold/cyclodextrin")
    preds_nocb = eval_ext_regime(np.where(cond["family"].values != "cucurbituril")[0], "family_cold/cucurbituril")
    preds_nocav = eval_ext_regime(np.where(cond["family"].values != "cavitand")[0], "family_cold/cavitand")

    itc_mask = ext["assay_technique"].values == "ITC"
    lp_pair = ext["strictly_pair_disjoint_leakproof"].astype(bool).values
    lp_gp = ext["strictly_guest_and_pair_disjoint_leakproof"].astype(bool).values
    lp_host = ext["strictly_host_disjoint_leakproof"].astype(bool).values

    cohorts = [
        ("full_suprabench_2383", preds_full, "ext_itc_pair_disjoint_all_81", itc_mask & lp_pair),
        ("full_suprabench_2383", preds_full, "ext_itc_guest_and_pair_disjoint_44", itc_mask & lp_gp),
        ("full_suprabench_2383", preds_full, "ext_itc_host_disjoint_all_37", itc_mask & lp_host),
        ("full_suprabench_2383", preds_full, "ext_itc_SAMPL7_9_unseen_modified_CDs_21", itc_mask & lp_host & (ext["host_family"].values == "cyclodextrin")),
        ("full_suprabench_2383", preds_full, "ext_itc_SAMPL7_TrimerTrip_clip_16", itc_mask & (ext["host_code"].values == "clip")),
        ("full_suprabench_2383", preds_full, "ext_itc_SAMPL9_WP6_pair_disjoint_10", itc_mask & lp_pair & (ext["host_family"].values == "pillararene")),
        ("suprabench_no_cyclodextrin_2031", preds_nocd, "ext_ood_cyclodextrin_all_itc_71", itc_mask & (ext["host_family"].values == "cyclodextrin")),
        ("suprabench_no_cyclodextrin_2031", preds_nocd, "ext_ood_cyclodextrin_guest_disjoint_itc", itc_mask & (ext["host_family"].values == "cyclodextrin") & (~ext["sb_overlap_nostereo_op_guest"].astype(bool).values)),
        ("suprabench_no_cucurbituril_1650", preds_nocb, "ext_ood_cucurbituril_all_itc_48", itc_mask & (ext["host_family"].values == "cucurbituril")),
        ("suprabench_no_cavitand_2304", preds_nocav, "ext_ood_cavitand_all_itc_46", itc_mask & (ext["host_family"].values == "cavitand")),
    ]
    null_names = ["sim_knn_tuned", "sim_knn_k5", "additive", "host_only_RF", "guest_only_RF", "train_mean_const"]
    ext_rows = []
    for tr_lbl, pmap, coh_name, cmask in cohorts:
        idx = np.where(cmask)[0]
        if len(idx) < 5:
            continue
        yt = y_ext[idx]
        null_r2_s = np.array([max(std_r2(yt, pmap[nm][s, idx]) for nm in null_names) for s in range(len(SEEDS))])
        bn_name = max(null_names, key=lambda nm: float(np.mean([std_r2(yt, pmap[nm][s, idx]) for s in range(len(SEEDS))])))
        for mname, parr in pmap.items():
            r2s = [std_r2(yt, parr[s, idx]) for s in range(len(SEEDS))]
            maes = [float(mean_absolute_error(yt, parr[s, idx])) for s in range(len(SEEDS))]
            rhos = [safe_spearman(yt, parr[s, idx]) for s in range(len(SEEDS))]
            offs = [float(np.mean(yt - parr[s, idx])) for s in range(len(SEEDS))]
            dms = [r2s[s] - null_r2_s[s] for s in range(len(SEEDS))]
            ext_rows.append({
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
                "margin_vs_best_null_mean": float(np.mean(dms)),
                "best_null_name": bn_name,
                "best_null_r2_mean": float(np.mean(null_r2_s)),
            })
    pd.DataFrame(ext_rows).to_csv(res_dir / "external_zeroshot_benchmark.csv", index=False)

    ext_g_sim = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, ext_g_fps), dtype=np.float32) for fp in ext_g_fps])
    cal_ext_rows = []
    rng = np.random.default_rng(20261206)
    for _, pmap, coh_name, cmask in [
        ("suprabench_no_cyclodextrin_2031", preds_nocd, "ext_ood_cyclodextrin_all_itc_71", itc_mask & (ext["host_family"].values == "cyclodextrin")),
        ("suprabench_no_cucurbituril_1650", preds_nocb, "ext_ood_cucurbituril_all_itc_48", itc_mask & (ext["host_family"].values == "cucurbituril")),
        ("suprabench_no_cavitand_2304", preds_nocav, "ext_ood_cavitand_all_itc_46", itc_mask & (ext["host_family"].values == "cavitand")),
        ("full_suprabench_2383", preds_full, "ext_itc_SAMPL7_TrimerTrip_clip_16", itc_mask & (ext["host_code"].values == "clip")),
    ]:
        sub_idx = np.where(cmask)[0]
        yt = y_ext[sub_idx]
        g_codes = ext["stereo_agnostic_op_guest_smiles"].values[sub_idx]
        ug = np.unique(g_codes)
        g_to_loc = {g: np.where(g_codes == g)[0] for g in ug}
        g_rep = {g: int(sub_idx[g_to_loc[g][0]]) for g in ug}
        for k in [5, 10]:
            if len(ug) <= k + 3:
                continue
            for mname in ["AttentiveFP", "PAIR_RF", "guest_only_RF"]:
                p0 = pmap[mname][0, sub_idx]
                for design in ["random", "fp_maximin"]:
                    r2_off, r2_ols, r2_shk, r2_cst = [], [], [], []
                    for _ in range(1500):
                        if design == "random":
                            sel_g = rng.choice(ug, size=k, replace=False)
                        else:
                            ce = np.array([g_rep[g] for g in ug], dtype=int)
                            dmat = 1.0 - ext_g_sim[np.ix_(ce, ce)]
                            ci_l = [int(rng.integers(0, len(ug)))]
                            md = dmat[ci_l[0]].copy()
                            md[ci_l[0]] = -1.0
                            for _ in range(1, k):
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
                        xc, yc = p0[cal_l], yt[cal_l]
                        xe, ye = p0[ev_l], yt[ev_l]
                        r2_off.append(std_r2(ye, xe + float(np.mean(yc - xc))))
                        xm, ym = float(np.mean(xc)), float(np.mean(yc))
                        sxx = float(np.sum((xc - xm) ** 2))
                        sxy = float(np.sum((xc - xm) * (yc - ym)))
                        if sxx > 1e-9:
                            r2_ols.append(std_r2(ye, ym + (sxy / sxx) * (xe - xm)))
                        r2_shk.append(std_r2(ye, ym + ((sxy + 2.0) / (sxx + 2.0)) * (xe - xm)))
                        r2_cst.append(std_r2(ye, np.full(len(ye), ym)))
                    for el, vals in [("offset", r2_off), ("ols", r2_ols), ("ridge_slope1", r2_shk)]:
                        arr = np.array(vals, dtype=np.float64)
                        cal_ext_rows.append({
                            "external_cohort": coh_name,
                            "k_labels": k,
                            "model": mname,
                            "design": design,
                            "estimator": el,
                            "raw_r2": std_r2(yt, p0),
                            "r2_median": float(np.median(arr)),
                            "r2_p10": float(np.percentile(arr, 10)),
                            "r2_p_gt_0": float(np.mean(arr > 0)),
                            "const_r2_median": float(np.median(r2_cst)),
                        })
    pd.DataFrame(cal_ext_rows).to_csv(res_dir / "external_fewshot_calibration.csv", index=False)
    print(f"[STAGE GPU COMPLETE in {time.perf_counter()-t_gpu:.1f}s]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "cpu", "gpu"], default="all")
    parser.add_argument(
        "--upstream-scrub-dir",
        type=Path,
        default=DEFAULT_SCRUB_ROOT,
        help="Path to repository root directory (or set SUPRABENCH_UPSTREAM_DIR).",
    )
    parser.add_argument(
        "--external-csv",
        type=Path,
        default=DEFAULT_EXT_CSV,
        help="Path to harmonized external ITC CSV (default: results/core_benchmark/external_itc/external_itc_harmonized.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_RES_DIR,
        help="Output directory for result CSVs (default: results/core_benchmark/results).",
    )
    args = parser.parse_args()
    scrub_root = args.upstream_scrub_dir.resolve()
    res_dir = args.out_dir.resolve()
    ext_csv = args.external_csv.resolve()

    if args.stage == "cpu":
        run_cpu_stage(scrub_root, res_dir)
    elif args.stage == "gpu":
        run_gpu_stage(scrub_root, res_dir, ext_csv)
    else:
        base_cmd = [
            sys.executable,
            "-B",
            "-u",
            str(Path(__file__).resolve()),
            "--upstream-scrub-dir",
            str(scrub_root),
            "--external-csv",
            str(ext_csv),
            "--out-dir",
            str(res_dir),
        ]
        subprocess.check_call([*base_cmd, "--stage", "gpu"])
        subprocess.check_call([*base_cmd, "--stage", "cpu"])


if __name__ == "__main__":
    main()
