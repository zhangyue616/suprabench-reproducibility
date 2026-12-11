#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
PROTO_ROOT = SCRIPT_DIR.parent
PAPER_ROOT = PROTO_ROOT.parents[1]
DEFAULT_SCRUB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REV_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROTO_ROOT / "results"

SEEDS = [0, 1, 2, 3, 4]
INNER_K = 4
R_KCAL = 0.00198720425864083
T_STD_K = 298.15
KCAL_PER_LOG10_KA = R_KCAL * T_STD_K * math.log(10.0)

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
TUNED_NULLS_INTERNAL = [
    "sim_knn_tuned",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "cond_only_RF",
    "source_only_RF",
]
NULLS_EXTERNAL = [
    "sim_knn_tuned",
    "sim_knn_k5",
    "additive",
    "host_only_RF",
    "guest_only_RF",
    "train_mean_const",
]
POINT_MODELS = [
    "PAIR_RF", "AttentiveFP", "Naive_50_50", "Convex_Inner_Stack",
    "LeafDeAliased_RF", "Inductive_OOD_Gate",
]
CONFORMAL_MODELS = [*POINT_MODELS, "Inductive_DeAliased_Gate"]
UNCERTAINTY_METHODS = [
    "Naive_5Seed_Gaussian_SD",
    "Unweighted_Cold_Conformal",
    "Similarity_Weighted_Cold_Conformal",
]


def atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, target)


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, target)


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def atomic_savez(target: Path, **arrays: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, target)


def std_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if sst <= 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / sst


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) <= 1e-12 or np.std(y_pred) <= 1e-12:
        return float("nan")
    val = spearmanr(y_true, y_pred).statistic
    return float(val) if np.isfinite(val) else float("nan")


def load_internal_dataset(scrub_root: Path) -> dict[str, Any]:
    cond = pd.read_csv(scrub_root / "data/clean/suprabench_bap_clean_cond.csv")
    tab = np.load(scrub_root / "data/canonical_cpu/features/tabular_features.npz")
    hc_folds = pd.read_csv(scrub_root / "data/canonical_cpu/folds/folds_host_canonical.csv")
    row_keys = (
        hc_folds[hc_folds["role"] == "test"][
            ["row_index", "canonical_host_sha256", "canonical_guest_sha256"]
        ]
        .drop_duplicates("row_index")
        .sort_values("row_index")
    )
    if len(row_keys) != 2383 or not (row_keys["row_index"].values == np.arange(2383)).all():
        raise RuntimeError("Canonical row_index alignment check failed.")
    return {
        "cond": cond,
        "y": tab["y"].astype(np.float64),
        "host_index": tab["host_index"].astype(np.int64),
        "guest_index": tab["guest_index"].astype(np.int64),
        "ch": row_keys["canonical_host_sha256"].to_numpy(),
        "cg": row_keys["canonical_guest_sha256"].to_numpy(),
        "family": cond["family"].to_numpy(),
        "X_pair": tab["X_pair"].astype(np.float32),
        "X_host": tab["X_host"].astype(np.float32),
        "X_guest": tab["X_guest"].astype(np.float32),
        "HostSim": tab["HostSim"].astype(np.float32),
        "GuestSim": tab["GuestSim"].astype(np.float32),
    }


def build_outer_splits(data: dict[str, Any], scrub_root: Path) -> list[dict[str, Any]]:
    splits: list[dict[str, Any]] = []
    for regime, fname, prefix in [
        ("host_cold", "folds_host_canonical.csv", "host_cold/fold_"),
        ("guest_cold", "folds_guest_canonical.csv", "guest_cold/fold_"),
        ("double_cold", "folds_double_canonical.csv", "double_cold/seed_"),
    ]:
        df_f = pd.read_csv(scrub_root / "data/canonical_cpu/folds" / fname)
        for fi in sorted(df_f["fold_index"].unique()):
            sub = df_f[df_f["fold_index"] == fi]
            tr = np.sort(sub[sub["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
            te = np.sort(sub[sub["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
            splits.append(
                {
                    "regime": regime,
                    "fold_id": f"{prefix}{int(fi)}",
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
            [i for i in range(len(fam)) if fam[i] != f and ch[i] not in te_ch], dtype=np.int64
        )
        if set(ch[tr]) & set(ch[te]):
            raise RuntimeError(f"Canonical host overlap in family_cold/{f}")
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
    for sp in splits:
        tr, te = sp["train"], sp["test"]
        if np.intersect1d(tr, te).size:
            raise RuntimeError(f"Outer train/test row overlap on {sp['fold_id']}")
        if sp["regime"] in ("host_cold", "double_cold", "family_cold") and np.intersect1d(ch[tr], ch[te]).size:
            raise RuntimeError(f"Outer host overlap on {sp['fold_id']}")
        if sp["regime"] in ("guest_cold", "double_cold") and np.intersect1d(data["cg"][tr], data["cg"][te]).size:
            raise RuntimeError(f"Outer guest overlap on {sp['fold_id']}")
    return splits


def greedy_balanced_group_bins(keys: np.ndarray, k_bins: int = INNER_K) -> np.ndarray:
    uniq, counts = np.unique(keys, return_counts=True)
    order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), str(uniq[i])))
    bin_totals = [0] * k_bins
    key_to_bin: dict[Any, int] = {}
    for idx in order:
        b = int(np.argmin(bin_totals))
        key_to_bin[uniq[idx]] = b
        bin_totals[b] += int(counts[idx])
    return np.array([key_to_bin[k] for k in keys], dtype=np.int64)


def build_inner_splits_by_kind(
    split_kind: str, tr: np.ndarray, ch: np.ndarray, cg: np.ndarray, k_bins: int = INNER_K
) -> list[tuple[np.ndarray, np.ndarray]]:
    if split_kind == "double_cold":
        hb = greedy_balanced_group_bins(ch[tr], k_bins)
        gb = greedy_balanced_group_bins(cg[tr], k_bins)
        out = []
        for k in range(k_bins):
            in_fit = tr[(hb != k) & (gb != k)]
            in_val = tr[(hb == k) & (gb == k)]
            if (set(ch[in_fit]) & set(ch[in_val])) or (set(cg[in_fit]) & set(cg[in_val])):
                raise RuntimeError("Inner double_cold overlap detected.")
            out.append((in_fit, in_val))
        return out
    if split_kind == "host_grouped":
        hb = greedy_balanced_group_bins(ch[tr], k_bins)
        out = []
        for k in range(k_bins):
            in_fit, in_val = tr[hb != k], tr[hb == k]
            if set(ch[in_fit]) & set(ch[in_val]):
                raise RuntimeError("Inner host_grouped overlap detected.")
            out.append((in_fit, in_val))
        return out
    if split_kind == "guest_grouped":
        gb = greedy_balanced_group_bins(cg[tr], k_bins)
        out = []
        for k in range(k_bins):
            in_fit, in_val = tr[gb != k], tr[gb == k]
            if set(cg[in_fit]) & set(cg[in_val]):
                raise RuntimeError("Inner guest_grouped overlap detected.")
            out.append((in_fit, in_val))
        return out
    if split_kind == "row_random":
        kf = KFold(n_splits=k_bins, shuffle=True, random_state=0)
        return [(tr[f], tr[v]) for f, v in kf.split(tr)]
    raise ValueError(f"Unknown inner split_kind: {split_kind}")


def task_matched_kind(regime: str) -> str:
    if regime == "double_cold":
        return "double_cold"
    if regime in ("host_cold", "family_cold", "row_random"):
        return "host_grouped"
    if regime == "guest_cold":
        return "guest_grouped"
    raise ValueError(f"Unknown regime: {regime}")


def gate_inner_kind(regime: str) -> str:
    return "double_cold" if regime == "double_cold" else "host_grouped"


_GPU_CTX: dict[str, Any] = {}


def _init_gpu_worker(scrub_root_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    scrub = Path(scrub_root_str)
    tab = np.load(scrub / "data/canonical_cpu/features/tabular_features.npz")
    gf = np.load(scrub / "data/canonical_cpu/features/graph_features.npz")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def pack_cpu(prefix: str):
        return (
            gf[f"{prefix}_x"].astype(np.float32),
            gf[f"{prefix}_edge_index"].astype(np.int64),
            gf[f"{prefix}_edge_attr"].astype(np.float32),
            gf[f"{prefix}_node_ptr"].astype(np.int64),
            gf[f"{prefix}_edge_ptr"].astype(np.int64),
        )

    _GPU_CTX["dev"] = dev
    _GPU_CTX["y"] = tab["y"].astype(np.float64)
    _GPU_CTX["hi"] = tab["host_index"].astype(np.int64)
    _GPU_CTX["gi"] = tab["guest_index"].astype(np.int64)
    _GPU_CTX["hp"] = pack_cpu("host")
    _GPU_CTX["gp"] = pack_cpu("guest")


def _slice_pack_to_gpu(pack: tuple[np.ndarray, ...], u_ids: np.ndarray, dev: Any):
    import torch

    x_a, ei_a, ea_a, np_a, ep_a = pack
    ns, ne = np_a[u_ids], np_a[u_ids + 1]
    nc = ne - ns
    tot_n = int(nc.sum())
    no = np.cumsum(nc) - nc
    bv = np.repeat(np.arange(len(u_ids), dtype=np.int64), nc)
    lnp = np.arange(tot_n, dtype=np.int64) - np.repeat(no, nc)
    x = torch.from_numpy(x_a[np.repeat(ns, nc) + lnp]).to(dev, non_blocking=True)
    bv_t = torch.from_numpy(bv).to(dev, non_blocking=True)
    es, ee = ep_a[u_ids], ep_a[u_ids + 1]
    ec = ee - es
    tot_e = int(ec.sum())
    if tot_e == 0:
        return (
            x,
            torch.zeros((2, 0), dtype=torch.long, device=dev),
            torch.zeros((0, 6), dtype=torch.float32, device=dev),
            bv_t,
        )
    eo = np.cumsum(ec) - ec
    lep = np.arange(tot_e, dtype=np.int64) - np.repeat(eo, ec)
    oei = np.repeat(es, ec) + lep
    ens = np.repeat(no, ec)
    ei = torch.from_numpy(ei_a[:, oei] + ens[None, :]).to(dev, non_blocking=True)
    ea = torch.from_numpy(ea_a[oei]).to(dev, non_blocking=True)
    return x, ei, ea, bv_t


def _run_afp_inner_oof_unit(task: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch_geometric.nn import AttentiveFP

    cache_path = Path(task["cache_path"])
    if cache_path.exists():
        return {"key": task["key"], "cached": True, "elapsed": 0.0}

    t0 = time.perf_counter()
    dev = _GPU_CTX["dev"]
    y_all = _GPU_CTX["y"]
    hi_all = _GPU_CTX["hi"]
    gi_all = _GPU_CTX["gi"]
    hp_c = _GPU_CTX["hp"]
    gp_c = _GPU_CTX["gp"]

    cfg = task["cfg"]
    d = int(cfg.get("hidden_dim", cfg.get("d", 128)))
    drop = float(cfg.get("dropout", cfg.get("drop", 0.1)))
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 1e-4))
    bs = int(cfg.get("batch_size", 256))
    sel_ep = int(task["selected_epochs"])
    max_ep = min(90, max(sel_ep + 14, 35))
    t_max_sched = int(task.get("sched_t_max", max_ep))

    inner_splits = [
        (np.asarray(f, dtype=np.int64), np.asarray(v, dtype=np.int64))
        for f, v in task["inner_splits"]
    ]

    class AFPPairNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.he = AttentiveFP(48, d, d, 6, 3, 2, drop)
            self.ge = AttentiveFP(48, d, d, 6, 3, 2, drop)
            self.head = nn.Sequential(
                nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, 1)
            )

        def forward(self, hp, gp, inv_h, inv_g):
            h = self.he(*hp)[inv_h]
            g = self.ge(*gp)[inv_g]
            return self.head(torch.cat([h, g, h * g, (h - g).abs()], dim=1)).squeeze(1)

    val_packs = []
    for _, iv in inner_splits:
        uh, inv_h = np.unique(hi_all[iv], return_inverse=True)
        ug, inv_g = np.unique(gi_all[iv], return_inverse=True)
        val_packs.append(
            (
                _slice_pack_to_gpu(hp_c, uh, dev),
                _slice_pack_to_gpu(gp_c, ug, dev),
                torch.from_numpy(inv_h).to(dev),
                torch.from_numpy(inv_g).to(dev),
            )
        )

    k_folds = len(inner_splits)
    curves_by_seed_fold: list[list[np.ndarray]] = []
    sse_by_seed_fold = np.zeros((len(SEEDS), k_folds, max_ep), dtype=np.float64)

    for si, s in enumerate(SEEDS):
        fold_curves: list[np.ndarray] = []
        for k, (in_fit, in_val) in enumerate(inner_splits):
            run_seed = s * 100 + k
            torch.manual_seed(run_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(run_seed)
            mu = float(np.mean(y_all[in_fit]))
            sd = float(np.std(y_all[in_fit]) + 1e-6)
            hf = hi_all[in_fit]
            gf_i = gi_all[in_fit]
            yf = torch.tensor((y_all[in_fit] - mu) / sd, dtype=torch.float32, device=dev)
            n_f = len(in_fit)

            net = AFPPairNet().to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(t_max_sched, max_ep), eta_min=1e-5
            )
            rng = np.random.RandomState(run_seed + 10007)
            v_curve = np.zeros((max_ep, len(in_val)), dtype=np.float64)
            yv_np = y_all[in_val]
            vpack = val_packs[k]

            for ep in range(max_ep):
                net.train()
                perm = rng.permutation(n_f)
                for st in range(0, n_f, bs):
                    bix = perm[st : st + bs]
                    uh, inv_h = np.unique(hf[bix], return_inverse=True)
                    ug, inv_g = np.unique(gf_i[bix], return_inverse=True)
                    opt.zero_grad(set_to_none=True)
                    pr = net(
                        _slice_pack_to_gpu(hp_c, uh, dev),
                        _slice_pack_to_gpu(gp_c, ug, dev),
                        torch.from_numpy(inv_h).to(dev, non_blocking=True),
                        torch.from_numpy(inv_g).to(dev, non_blocking=True),
                    )
                    loss = ((pr - yf[bix]) ** 2).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                sch.step()
                net.eval()
                with torch.no_grad():
                    vp = (net(*vpack) * sd + mu).cpu().numpy().astype(np.float64)
                v_curve[ep] = vp
                sse_by_seed_fold[si, k, ep] = float(np.sum((yv_np - vp) ** 2))
            fold_curves.append(v_curve)
        curves_by_seed_fold.append(fold_curves)

    val_indices = np.concatenate([iv for _, iv in inner_splits]).astype(np.int64)
    val_fold_ids = np.concatenate(
        [np.full(len(iv), k, dtype=np.int64) for k, (_, iv) in enumerate(inner_splits)]
    )
    oof_preds = np.zeros((len(SEEDS), len(val_indices)), dtype=np.float64)
    oof_epochs = np.zeros((len(SEEDS), k_folds), dtype=np.int64)

    min_ep_idx = min(9, max_ep - 1)
    for si in range(len(SEEDS)):
        chunks = []
        for k in range(k_folds):
            other_mask = [j for j in range(k_folds) if j != k]
            other_sse = np.sum(sse_by_seed_fold[si, other_mask, :], axis=0)
            best_ep_idx = min_ep_idx + int(np.argmin(other_sse[min_ep_idx:]))
            oof_epochs[si, k] = best_ep_idx + 1
            chunks.append(curves_by_seed_fold[si][k][best_ep_idx])
        oof_preds[si] = np.concatenate(chunks)

    atomic_savez(
        cache_path,
        val_indices=val_indices,
        val_fold_ids=val_fold_ids,
        oof_preds=oof_preds,
        oof_epochs=oof_epochs,
    )
    return {"key": task["key"], "cached": False, "elapsed": time.perf_counter() - t0}


def select_full_suprabench_configs(
    data: dict[str, Any], scrub_root: Path, cache_dir: Path, cpu_workers: int
) -> dict[str, Any]:
    cfg_cache = cache_dir / "full_suprabench_2383_hpo.json"
    if cfg_cache.exists():
        return json.loads(cfg_cache.read_text(encoding="utf-8"))

    import torch
    import torch.nn as nn
    from torch_geometric.nn import AttentiveFP, GINEConv, global_mean_pool

    print("[Stage 1a] Selecting inner-cold HPO configs for full_suprabench_2383...", flush=True)
    tr = np.arange(len(data["y"]), dtype=np.int64)
    inner = build_inner_splits_by_kind("host_grouped", tr, data["ch"], data["cg"], INNER_K)
    y = data["y"]

    rf_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 0.33, 0.6]
        for msl in [1, 2]
        for md in [None, 12]
    ]
    rf_lowdim_grid = [
        {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl, "max_depth": md}
        for mf in ["sqrt", 1.0]
        for msl in [1, 3, 5]
        for md in [None, 8]
    ]

    selected: dict[str, Any] = {}
    for mname, X_mat, grid in [
        ("PAIR_RF", data["X_pair"], rf_grid),
        ("host_only_RF", data["X_host"], rf_lowdim_grid),
        ("guest_only_RF", data["X_guest"], rf_lowdim_grid),
    ]:
        bm, bc = 1e18, grid[0]
        for c in grid:
            sse, nv = 0.0, 0
            for it, iv in inner:
                pr = (
                    RandomForestRegressor(random_state=0, n_jobs=cpu_workers, **{**c, "n_estimators": 60})
                    .fit(X_mat[it], y[it])
                    .predict(X_mat[iv])
                )
                sse += float(np.sum((y[iv] - pr) ** 2))
                nv += len(iv)
            if sse / max(nv, 1) < bm:
                bm, bc = sse / max(nv, 1), c
        selected[mname] = {"config": bc, "epochs": -1}

    best_k, bkm = 5, 1e18
    for ck in [1, 3, 5, 10, 15]:
        sse, nv = 0.0, 0
        for it, iv in inner:
            cs = 0.5 * (
                data["HostSim"][np.ix_(data["host_index"][iv], data["host_index"][it])]
                + data["GuestSim"][np.ix_(data["guest_index"][iv], data["guest_index"][it])]
            )
            kk = min(ck, cs.shape[1])
            ti = np.argpartition(-cs, kk - 1, axis=1)[:, :kk]
            w = np.take_along_axis(cs, ti, axis=1) + 1e-6
            pr = np.sum(w * y[it][ti], axis=1) / np.sum(w, axis=1)
            sse += float(np.sum((y[iv] - pr) ** 2))
            nv += len(iv)
        if sse / max(nv, 1) < bkm:
            bkm, best_k = sse / max(nv, 1), ck
    selected["sim_knn_tuned"] = {"config": {"k": best_k}, "epochs": -1}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gf = np.load(scrub_root / "data/canonical_cpu/features/graph_features.npz")
    hp_c = (
        gf["host_x"].astype(np.float32),
        gf["host_edge_index"].astype(np.int64),
        gf["host_edge_attr"].astype(np.float32),
        gf["host_node_ptr"].astype(np.int64),
        gf["host_edge_ptr"].astype(np.int64),
    )
    gp_c = (
        gf["guest_x"].astype(np.float32),
        gf["guest_edge_index"].astype(np.int64),
        gf["guest_edge_attr"].astype(np.float32),
        gf["guest_node_ptr"].astype(np.int64),
        gf["guest_edge_ptr"].astype(np.int64),
    )
    hi_all, gi_all = data["host_index"], data["guest_index"]

    class GINEEnc(nn.Module):
        def __init__(self, d=128, drop=0.1):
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
            self.afp = AttentiveFP(48, d, d, 6, 3, 2, drop)

        def forward(self, x, ei, ea, b):
            return self.afp(x, ei, ea, b)

    class PairNet(nn.Module):
        def __init__(self, arch, d=128, drop=0.1):
            super().__init__()
            self.he = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.ge = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.head = nn.Sequential(
                nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, 1)
            )

        def forward(self, hp, inv_h, gp, inv_g):
            h = self.he(*hp)[inv_h]
            g = self.ge(*gp)[inv_g]
            return self.head(torch.cat([h, g, h * g, (h - g).abs()], dim=1)).squeeze(1)

    eval_packs = []
    for it, iv in inner:
        uh, inv_h = np.unique(hi_all[iv], return_inverse=True)
        ug, inv_g = np.unique(gi_all[iv], return_inverse=True)
        eval_packs.append(
            (
                it,
                iv,
                _slice_pack_to_gpu(hp_c, uh, dev),
                torch.from_numpy(inv_h).to(dev),
                _slice_pack_to_gpu(gp_c, ug, dev),
                torch.from_numpy(inv_g).to(dev),
            )
        )
    n_val_tot = sum(len(iv) for _, iv in inner)
    grid_gnn = [
        {"hidden_dim": d, "lr": lr, "dropout": dr, "batch_size": 256, "weight_decay": 1e-4}
        for d in [64, 128]
        for lr in [5e-4, 1.5e-3, 3e-3]
        for dr in [0.1, 0.25]
    ]
    max_ep, patience, warmup = 100, 16, 14

    for arch in ["AttentiveFP", "GINE"]:
        best_mse, best_cfg, best_ep = 1e18, grid_gnn[0], 35
        for cfg in grid_gnn:
            folds_state = []
            for fi, (it, iv, hp_v, hi_v, gp_v, gi_v) in enumerate(eval_packs):
                torch.manual_seed(100 + fi)
                rng = np.random.RandomState(100 + fi)
                mu = float(np.mean(y[it]))
                sd = float(np.std(y[it]) + 1e-6)
                net = PairNet(arch, cfg["hidden_dim"], cfg["dropout"]).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=1e-5)
                yf = torch.tensor((y[it] - mu) / sd, dtype=torch.float32, device=dev)
                folds_state.append((it, yf, iv, hp_v, hi_v, gp_v, gi_v, rng, mu, sd, net, opt, sch))

            best_c_mse, best_c_ep, wait = 1e18, warmup + 1, 0
            for ep in range(max_ep):
                sse_ep = 0.0
                for it, yf, iv, hp_v, hi_v, gp_v, gi_v, rng, mu, sd, net, opt, sch in folds_state:
                    net.train()
                    perm = rng.permutation(len(it))
                    for st in range(0, len(it), 256):
                        bix = perm[st : st + 256]
                        bt = it[bix]
                        uh, inv_h = np.unique(hi_all[bt], return_inverse=True)
                        ug, inv_g = np.unique(gi_all[bt], return_inverse=True)
                        opt.zero_grad(set_to_none=True)
                        pr = net(
                            _slice_pack_to_gpu(hp_c, uh, dev),
                            torch.from_numpy(inv_h).to(dev, non_blocking=True),
                            _slice_pack_to_gpu(gp_c, ug, dev),
                            torch.from_numpy(inv_g).to(dev, non_blocking=True),
                        )
                        loss = ((pr - yf[bix]) ** 2).mean()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                        opt.step()
                    sch.step()
                    net.eval()
                    with torch.no_grad():
                        vp = (net(hp_v, hi_v, gp_v, gi_v) * sd + mu).cpu().numpy()
                    sse_ep += float(np.sum((y[iv] - vp) ** 2))
                mse_ep = sse_ep / max(n_val_tot, 1)
                if ep >= warmup:
                    if mse_ep < best_c_mse - 1e-5:
                        best_c_mse, best_c_ep, wait = mse_ep, ep + 1, 0
                    else:
                        wait += 1
                        if wait >= patience:
                            break
            if best_c_mse < best_mse:
                best_mse, best_cfg, best_ep = best_c_mse, cfg, best_c_ep
        selected[arch] = {"config": best_cfg, "epochs": best_ep}

    atomic_write_bytes(cfg_cache, json.dumps(selected, indent=2, sort_keys=True).encode("utf-8"))
    return selected


def run_stage_gpu_inner(
    data: dict[str, Any],
    splits: list[dict[str, Any]],
    hpo_df: pd.DataFrame,
    scrub_root: Path,
    cache_dir: Path,
    gpu_workers: int,
    cpu_workers: int,
) -> None:
    full_hpo = select_full_suprabench_configs(data, scrub_root, cache_dir, cpu_workers)
    afp_cache_dir = cache_dir / "afp_inner"
    afp_cache_dir.mkdir(parents=True, exist_ok=True)

    ch, cg = data["ch"], data["cg"]
    tasks_by_key: dict[str, dict[str, Any]] = {}

    for sp in splits:
        fid = sp["fold_id"]
        safe_id = fid.replace("/", "__")
        tr = sp["train"]
        row = hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "AttentiveFP")].iloc[0]
        cfg = json.loads(row["selected_config"])
        sel_ep = int(row["selected_epochs"])

        for skind in {task_matched_kind(sp["regime"]), gate_inner_kind(sp["regime"])}:
            key = f"{safe_id}__{skind}"
            if key in tasks_by_key:
                continue
            in_sp = build_inner_splits_by_kind(skind, tr, ch, cg, INNER_K)
            tasks_by_key[key] = {
                "key": key,
                "cache_path": str(afp_cache_dir / f"{key}.npz"),
                "cfg": cfg,
                "selected_epochs": sel_ep,
                "sched_t_max": max(sel_ep, 40),
                "inner_splits": [(f.tolist(), v.tolist()) for f, v in in_sp],
            }

    tr_full = np.arange(len(data["y"]), dtype=np.int64)
    key_full = "full_suprabench_2383__host_grouped"
    in_full = build_inner_splits_by_kind("host_grouped", tr_full, ch, cg, INNER_K)
    tasks_by_key[key_full] = {
        "key": key_full,
        "cache_path": str(afp_cache_dir / f"{key_full}.npz"),
        "cfg": full_hpo["AttentiveFP"]["config"],
        "selected_epochs": int(full_hpo["AttentiveFP"]["epochs"]),
        "sched_t_max": 100,
        "inner_splits": [(f.tolist(), v.tolist()) for f, v in in_full],
    }

    pending = [t for t in tasks_by_key.values() if not Path(t["cache_path"]).exists()]
    # Run longer batches first so a few large folds do not leave most workers idle at the end.
    pending.sort(key=lambda t: (
        min(90, max(t["selected_epochs"] + 14, 35))
        * sum(math.ceil(len(fit) / t["cfg"].get("batch_size", 256)) for fit, _ in t["inner_splits"])
    ), reverse=True)
    print(
        f"[Stage 1b] AttentiveFP inner OOF units: total={len(tasks_by_key)}, pending={len(pending)} (workers={gpu_workers})",
        flush=True,
    )
    if not pending:
        return

    t0 = time.perf_counter()
    done_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=gpu_workers,
        initializer=_init_gpu_worker,
        initargs=(str(scrub_root),),
    ) as pool:
        futs = [pool.submit(_run_afp_inner_oof_unit, t) for t in pending]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done_cnt += 1
            print(
                f"  [{done_cnt}/{len(pending)}] finished {res['key']} ({res['elapsed']:.1f}s, total={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )


def build_external_bundle(
    data: dict[str, Any], ext_csv: Path
) -> dict[str, Any]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    ext_all = pd.read_csv(ext_csv)
    ext = ext_all[~ext_all["is_repackaged_sampl6_9"].astype(bool)].copy().reset_index(drop=True)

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

    def dvec(smi: str) -> np.ndarray:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"Invalid SMILES: {smi}")
        return np.array([float(fn(m)) for _, fn in desc_fns], dtype=np.float32)

    def sdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)

    ext_h_smi = ext["host_smiles"].tolist()
    ext_g_smi = ext["guest_smiles"].tolist()
    H = np.vstack([dvec(s) for s in ext_h_smi]).astype(np.float32)
    G = np.vstack([dvec(s) for s in ext_g_smi]).astype(np.float32)
    P = np.column_stack(
        [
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
        ]
    ).astype(np.float32)
    X_pair_ext = np.hstack([H, G, P]).astype(np.float32)

    cond = data["cond"]
    hi = data["host_index"]
    gi = data["guest_index"]
    n_uh = data["HostSim"].shape[0]
    n_ug = data["GuestSim"].shape[0]
    uh_smi = [""] * n_uh
    ug_smi = [""] * n_ug
    for r_i, (hs, gs) in enumerate(zip(cond["host_smiles"], cond["guest_smiles"])):
        if not uh_smi[hi[r_i]]:
            uh_smi[hi[r_i]] = hs
        if not ug_smi[gi[r_i]]:
            ug_smi[gi[r_i]] = gs

    sb_h_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in uh_smi
    ]
    sb_g_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in ug_smi
    ]
    ext_h_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
        for s in ext_h_smi
    ]
    ext_g_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
        for s in ext_g_smi
    ]

    ext_h_sim_u = np.vstack(
        [np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_h_fps), dtype=np.float32) for fp in ext_h_fps]
    )
    ext_g_sim_u = np.vstack(
        [np.array(DataStructs.BulkTanimotoSimilarity(fp, sb_g_fps), dtype=np.float32) for fp in ext_g_fps]
    )
    ext_g_self_sim = np.vstack(
        [np.array(DataStructs.BulkTanimotoSimilarity(fp, ext_g_fps), dtype=np.float32) for fp in ext_g_fps]
    )

    return {
        "ext_df": ext,
        "y_ext": ext["log10_Ka_std"].to_numpy(dtype=np.float64),
        "X_pair_ext": X_pair_ext,
        "X_host_ext": H,
        "X_guest_ext": G,
        "ext_h_sim_u": ext_h_sim_u,
        "ext_g_sim_u": ext_g_sim_u,
        "ext_g_self_sim": ext_g_self_sim,
    }


def audit_external_holdouts(
    data: dict[str, Any], ext: pd.DataFrame, scrub_root: Path,
) -> dict[str, tuple[int, int]]:
    from rdkit import Chem

    host_ids = pd.read_csv(scrub_root / "data/folds/host_id_map.csv", usecols=["host_smiles", "host_id"])
    keys = pd.read_csv(
        scrub_root / "results/parent_identity_b1/identity/v2_identity_mapping.csv",
        usecols=["role", "identity_id", "parent_neutralized_operational_key"],
    )
    host_keys = keys[keys["role"] == "host"].set_index("identity_id")["parent_neutralized_operational_key"]

    def without_stereo(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    host_keys = host_keys.map(without_stereo)
    # Chemical-equivalence corrections in build_external_itc_harmonized.py.
    for host_id, codes in [(18, ["oam", "TEMOA"]), (20, ["WP6"])]:
        host_keys.loc[host_id] = ext.loc[
            ext["host_code"].isin(codes), "stereo_agnostic_op_host_smiles"
        ].iloc[0]
    train_keys = data["cond"]["host_smiles"].map(host_ids.set_index("host_smiles")["host_id"]).map(host_keys)
    if train_keys.isna().any():
        raise RuntimeError("Unmapped SupraBench host in external overlap audit")
    itc = ext["assay_technique"].eq("ITC")
    n_cd = itc & ext["host_family"].eq("cyclodextrin")
    n_cb = itc & ext["host_family"].eq("cucurbituril")
    cohorts = {
        "ITC pair-disjoint": (itc & ext["strictly_pair_disjoint_leakproof"], "sb_overlap_chem_equiv_pair", 81),
        "ITC guest- and pair-disjoint": (itc & ext["strictly_guest_and_pair_disjoint_leakproof"], "sb_overlap_chem_equiv_pair", 44),
        "ITC unseen modified CDs": (n_cd & ext["strictly_host_disjoint_leakproof"], "sb_overlap_chem_equiv_host", 21),
    }
    counts: dict[str, tuple[int, int]] = {}
    for name, (mask, overlap_field, expected) in cohorts.items():
        n, overlap = int(mask.sum()), int(ext.loc[mask, overlap_field].sum())
        if n != expected or overlap:
            raise RuntimeError(f"External cohort {name}: {n} rows and {overlap} overlaps")
        counts[name] = (overlap, n)
    for family, mask, expected in [("cyclodextrin", n_cd, 71), ("cucurbituril", n_cb, 48)]:
        seen_hosts = train_keys[data["family"] != family]
        n = int(mask.sum())
        overlap = int(ext.loc[mask, "stereo_agnostic_op_host_smiles"].isin(seen_hosts).sum())
        if n != expected or overlap:
            raise RuntimeError(f"External reduced-training {family}: {n} rows and {overlap} overlapping hosts")
        counts[f"ITC {family} with target family omitted from training"] = (overlap, n)
    return counts


def run_stage_gpu_external(
    data: dict[str, Any],
    ext_bundle: dict[str, Any],
    hpo_df: pd.DataFrame,
    cache_dir: Path,
    rev_root: Path,
    cpu_workers: int,
) -> dict[str, np.ndarray]:
    ext_cache = cache_dir / "external_base_preds.npz"
    if ext_cache.exists():
        print("[Stage 2] Reusing external base prediction cache.", flush=True)
        with np.load(ext_cache) as loaded:
            return {k: loaded[k] for k in loaded.files}

    import torch
    import torch.nn as nn
    from rdkit import Chem
    from torch_geometric.nn import AttentiveFP, GINEConv, global_mean_pool

    print("[Stage 2] Regenerating 5-seed external ITC predictions on GPU...", flush=True)
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_hpo = json.loads((cache_dir / "full_suprabench_2383_hpo.json").read_text(encoding="utf-8"))

    elems = [6, 7, 8, 16, 15, 9, 17, 35, 53, 11, 5, 14, 1, 3, 19, 20, 30, 64]
    bt = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }

    def onehot(val: Any, allowed: list[Any]) -> list[float]:
        v = [0.0] * (len(allowed) + 1)
        v[allowed.index(val) if val in allowed else -1] = 1.0
        return v

    def atomf(a: Any) -> list[float]:
        return (
            onehot(a.GetAtomicNum(), elems)
            + onehot(min(a.GetDegree(), 6), list(range(7)))
            + onehot(int(np.clip(a.GetFormalCharge(), -2, 2)), [-2, -1, 0, 1, 2])
            + onehot(str(a.GetHybridization()), ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2"])
            + [float(a.GetIsAromatic()), float(a.IsInRing())]
            + onehot(min(a.GetTotalNumHs(), 4), list(range(5)))
        )

    def bondf(b: Any) -> list[float]:
        v = [0.0, 0.0, 0.0, 0.0]
        v[bt.get(b.GetBondType(), 0)] = 1.0
        return v + [float(b.GetIsConjugated()), float(b.IsInRing())]

    def pack_graphs_gpu(smiles_list: list[str]) -> dict[str, Any]:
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
            ea_t = (
                torch.tensor(ea, dtype=torch.float32)
                if ea
                else torch.zeros((0, 6), dtype=torch.float32)
            )
            xs.append(x)
            eis.append(ei_t)
            eas.append(ea_t)
            n_ptr.append(n_ptr[-1] + int(x.shape[0]))
            e_ptr.append(e_ptr[-1] + int(ei_t.shape[1]))
        return {
            "x": torch.cat(xs, dim=0).to(dev),
            "edge_index": torch.cat(eis, dim=1).to(dev)
            if sum(t.shape[1] for t in eis) > 0
            else torch.zeros((2, 0), dtype=torch.long, device=dev),
            "edge_attr": torch.cat(eas, dim=0).to(dev)
            if sum(t.shape[0] for t in eas) > 0
            else torch.zeros((0, 6), dtype=torch.float32, device=dev),
            "node_ptr": torch.tensor(n_ptr, dtype=torch.long, device=dev),
            "edge_ptr": torch.tensor(e_ptr, dtype=torch.long, device=dev),
        }

    def slice_packed_gpu(packed: dict[str, Any], u_ids_t: Any):
        ns, ne = packed["node_ptr"][u_ids_t], packed["node_ptr"][u_ids_t + 1]
        nc = ne - ns
        tot_n = int(nc.sum().item())
        no = torch.cumsum(nc, 0) - nc
        bv = torch.repeat_interleave(torch.arange(len(u_ids_t), device=dev), nc)
        lnp = torch.arange(tot_n, device=dev) - torch.repeat_interleave(no, nc)
        x = packed["x"][torch.repeat_interleave(ns, nc) + lnp]
        es, ee = packed["edge_ptr"][u_ids_t], packed["edge_ptr"][u_ids_t + 1]
        ec = ee - es
        tot_e = int(ec.sum().item())
        if tot_e == 0:
            return (
                x,
                torch.zeros((2, 0), dtype=torch.long, device=dev),
                torch.zeros((0, 6), dtype=torch.float32, device=dev),
                bv,
            )
        eo = torch.cumsum(ec, 0) - ec
        lep = torch.arange(tot_e, device=dev) - torch.repeat_interleave(eo, ec)
        oei = torch.repeat_interleave(es, ec) + lep
        ens = torch.repeat_interleave(no, ec)
        return (
            x,
            packed["edge_index"][:, oei] + ens.unsqueeze(0),
            packed["edge_attr"][oei],
            bv,
        )

    class GINEEnc(nn.Module):
        def __init__(self, d=128, drop=0.1):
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
            self.afp = AttentiveFP(48, d, d, 6, 3, 2, drop)

        def forward(self, x, ei, ea, b):
            return self.afp(x, ei, ea, b)

    class InductivePairNet(nn.Module):
        def __init__(self, arch, d=128, drop=0.1):
            super().__init__()
            self.host_enc = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.guest_enc = GINEEnc(d, drop) if arch == "GINE" else AFPEnc(d, drop)
            self.head = nn.Sequential(
                nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, 1)
            )

        def forward(self, hp, hi_i, gp, gi_i):
            he = self.host_enc(*hp)[hi_i]
            ge = self.guest_enc(*gp)[gi_i]
            return self.head(torch.cat([he, ge, he * ge, (he - ge).abs()], dim=1)).squeeze(1)

    cond = data["cond"]
    y_sb_all = data["y"]
    y_gpu = torch.tensor(y_sb_all, dtype=torch.float32, device=dev)
    sb_h_smi = cond["host_smiles"].tolist()
    sb_g_smi = cond["guest_smiles"].tolist()
    u_hsb, row_hidx = np.unique(sb_h_smi, return_inverse=True)
    u_gsb, row_gidx = np.unique(sb_g_smi, return_inverse=True)
    hp_sb = pack_graphs_gpu(list(u_hsb))
    gp_sb = pack_graphs_gpu(list(u_gsb))
    row_hidx_t = torch.tensor(row_hidx, dtype=torch.long, device=dev)
    row_gidx_t = torch.tensor(row_gidx, dtype=torch.long, device=dev)

    ext = ext_bundle["ext_df"]
    uh_ext, hi_ext = np.unique(ext["host_smiles"].tolist(), return_inverse=True)
    ug_ext, gi_ext = np.unique(ext["guest_smiles"].tolist(), return_inverse=True)
    hp_ext = slice_packed_gpu(
        pack_graphs_gpu(list(uh_ext)), torch.arange(len(uh_ext), dtype=torch.long, device=dev)
    )
    gp_ext = slice_packed_gpu(
        pack_graphs_gpu(list(ug_ext)), torch.arange(len(ug_ext), dtype=torch.long, device=dev)
    )
    hi_ext_t = torch.tensor(hi_ext, dtype=torch.long, device=dev)
    gi_ext_t = torch.tensor(gi_ext, dtype=torch.long, device=dev)

    def lookup_cfg(ffid: str | None, mname: str):
        if ffid is None:
            entry = full_hpo[mname]
            return entry["config"], int(entry["epochs"])
        sub = hpo_df[(hpo_df["fold_id"] == ffid) & (hpo_df["model"] == mname)].iloc[0]
        return json.loads(sub["selected_config"]), int(sub["selected_epochs"])

    def fit_gnn_ext(arch: str, tr: np.ndarray, cfg: dict[str, Any], best_ep: int) -> np.ndarray:
        max_ep, batch_sz = 100, 256
        d = int(cfg.get("hidden_dim", cfg.get("d", 128)))
        drop = float(cfg.get("dropout", cfg.get("drop", 0.1)))
        lr = float(cfg["lr"])
        preds_5 = []
        tr_t = torch.tensor(tr, dtype=torch.long, device=dev)
        for s in SEEDS:
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
            rng = np.random.RandomState(s)
            mu = float(np.mean(y_sb_all[tr]))
            sd = float(np.std(y_sb_all[tr])) + 1e-6
            net = InductivePairNet(arch, d, drop).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=1e-5)
            for _ in range(best_ep):
                net.train()
                perm = torch.tensor(rng.permutation(len(tr)), dtype=torch.long, device=dev)
                for st in range(0, len(tr), batch_sz):
                    bt_i = tr_t[perm[st : st + batch_sz]]
                    uh, hi_b = torch.unique(row_hidx_t[bt_i], sorted=True, return_inverse=True)
                    ug, gi_b = torch.unique(row_gidx_t[bt_i], sorted=True, return_inverse=True)
                    yt = (y_gpu[bt_i] - mu) / sd
                    opt.zero_grad()
                    pr = net(
                        slice_packed_gpu(hp_sb, uh),
                        hi_b,
                        slice_packed_gpu(gp_sb, ug),
                        gi_b,
                    )
                    loss = ((pr - yt) ** 2).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                sch.step()
            net.eval()
            with torch.no_grad():
                p_e = (net(hp_ext, hi_ext_t, gp_ext, gi_ext_t) * sd + mu).cpu().numpy()
            preds_5.append(p_e.astype(np.float64))
        return np.vstack(preds_5)

    regimes_ext = [
        ("full_suprabench_2383", np.arange(len(cond), dtype=np.int64), None),
        (
            "suprabench_no_cyclodextrin_2031",
            np.where(cond["family"].values != "cyclodextrin")[0].astype(np.int64),
            "family_cold/cyclodextrin",
        ),
        (
            "suprabench_no_cucurbituril_1650",
            np.where(cond["family"].values != "cucurbituril")[0].astype(np.int64),
            "family_cold/cucurbituril",
        ),
    ]

    arrays: dict[str, np.ndarray] = {}
    for reg_lbl, tr, ffid in regimes_ext:
        for mname, X_sb, X_ex in [
            ("PAIR_RF", data["X_pair"], ext_bundle["X_pair_ext"]),
            ("host_only_RF", data["X_host"], ext_bundle["X_host_ext"]),
            ("guest_only_RF", data["X_guest"], ext_bundle["X_guest_ext"]),
        ]:
            fc, _ = lookup_cfg(ffid, mname)
            arrays[f"{reg_lbl}__{mname}"] = np.vstack(
                [
                     RandomForestRegressor(random_state=s, n_jobs=cpu_workers, **fc)
                    .fit(X_sb[tr], y_sb_all[tr])
                    .predict(X_ex)
                    for s in SEEDS
                ]
            ).astype(np.float64)

        ym = float(np.mean(y_sb_all[tr]))
        arrays[f"{reg_lbl}__additive"] = (
            arrays[f"{reg_lbl}__host_only_RF"] + arrays[f"{reg_lbl}__guest_only_RF"] - ym
        )
        arrays[f"{reg_lbl}__train_mean_const"] = np.full(
            (len(SEEDS), len(ext)), ym, dtype=np.float64
        )

        fk_cfg, _ = lookup_cfg(ffid, "sim_knn_tuned")
        best_k = int(fk_cfg["k"])
        csim_ext = 0.5 * (
            ext_bundle["ext_h_sim_u"][:, data["host_index"][tr]]
            + ext_bundle["ext_g_sim_u"][:, data["guest_index"][tr]]
        )
        for mn, kv in [("sim_knn_k5", 5), ("sim_knn_tuned", best_k)]:
            kk = min(kv, csim_ext.shape[1])
            ti = np.argpartition(-csim_ext, kk - 1, axis=1)[:, :kk]
            w = np.take_along_axis(csim_ext, ti, axis=1) + 1e-6
            arrays[f"{reg_lbl}__{mn}"] = np.tile(
                (np.sum(w * y_sb_all[tr][ti], axis=1) / np.sum(w, axis=1)).astype(np.float64),
                (len(SEEDS), 1),
            )

        for arch in ["AttentiveFP", "GINE"]:
            gcfg, gep = lookup_cfg(ffid, arch)
            arrays[f"{reg_lbl}__{arch}"] = fit_gnn_ext(arch, tr, gcfg, gep)
            print(f"  {reg_lbl} {arch}: 5 seeds complete ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    ref_csv = rev_root / "results/core_benchmark/results/external_zeroshot_benchmark.csv"
    if ref_csv.exists():
        ref_df = pd.read_csv(ref_csv)
        itc_mask = ext["assay_technique"].values == "ITC"
        lp_pair = ext["strictly_pair_disjoint_leakproof"].astype(bool).values
        idx81 = np.where(itc_mask & lp_pair)[0]
        r2_rf_81 = float(
            np.mean(
                [
                    std_r2(ext_bundle["y_ext"][idx81], arrays["full_suprabench_2383__PAIR_RF"][s, idx81])
                    for s in range(len(SEEDS))
                ]
            )
        )
        ref_rf_81 = float(
            ref_df[
                (ref_df["external_cohort"] == "ext_itc_pair_disjoint_all_81")
                & (ref_df["model"] == "PAIR_RF")
            ]["r2_mean"].iloc[0]
        )
        print(
            f"  External PAIR_RF n=81: local R2={r2_rf_81:.6f}, frozen R2={ref_rf_81:.6f}, "
            f"delta={r2_rf_81-ref_rf_81:+.6f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    atomic_savez(ext_cache, **arrays)
    print(f"[Stage 2] External base predictions saved in {time.perf_counter() - t0:.1f}s.", flush=True)
    return arrays


def compute_eb_host_stats(
    y_tr: np.ndarray, h_tr: np.ndarray, n_total_hosts: int, m_prior: float = 3.0
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u_h, inv_h = np.unique(h_tr, return_inverse=True)
    cnts = np.bincount(inv_h)
    row_h_weights = 1.0 / cnts[inv_h]
    h_means = np.bincount(inv_h, weights=y_tr) / cnts
    mu_host_bal = float(np.mean(h_means))
    alpha_u = (cnts / (cnts + m_prior)) * (h_means - mu_host_bal)
    alpha_full = np.zeros(n_total_hosts, dtype=np.float64)
    alpha_full[u_h] = alpha_u
    return mu_host_bal, u_h, alpha_u, alpha_full, row_h_weights


def extract_forest_leaf_tensors(
    est: RandomForestRegressor,
    X_fit: np.ndarray,
    h_fit: np.ndarray,
    res_fit: np.ndarray,
    X_qry: np.ndarray,
    qry_host_sim_to_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fit_leaves = est.apply(X_fit)
    qry_leaves = est.apply(X_qry)
    n_trees = fit_leaves.shape[1]
    n_qry = len(X_qry)

    mu_leaf = np.zeros((n_qry, n_trees), dtype=np.float64)
    delta_leaf = np.zeros((n_qry, n_trees), dtype=np.float64)
    s_leaf = np.zeros((n_qry, n_trees), dtype=np.float64)
    query_rows = np.arange(n_qry)
    for ti, tree in enumerate(est.estimators_):
        tl = fit_leaves[:, ti]
        ql = qry_leaves[:, ti]
        mu_leaf[:, ti] = tree.tree_.value[ql, 0, 0]
        # Each reached leaf contains at least one fit row. Expand only the
        # actual query-to-leaf memberships needed by the similarity maximum.
        order = np.argsort(tl)
        tl_s = tl[order]
        starts = np.searchsorted(tl_s, ql)
        counts = np.searchsorted(tl_s, ql, side="right") - starts
        delta_leaf[:, ti] = np.bincount(tl, weights=res_fit)[ql] / counts
        offsets = np.cumsum(counts) - counts
        rows = np.repeat(query_rows, counts)
        members = order[np.repeat(starts - offsets, counts) + np.arange(len(rows))]
        np.maximum.at(s_leaf[:, ti], rows, qry_host_sim_to_all[rows, h_fit[members]])
    return mu_leaf, delta_leaf, s_leaf


def compute_similarity_features_from_matrices(
    qry_hsim_fit: np.ndarray, qry_gsim_fit: np.ndarray, s_leaf_mean: np.ndarray
) -> np.ndarray:
    sh_max = np.max(qry_hsim_fit, axis=1)
    kk = min(5, qry_hsim_fit.shape[1])
    sh_top5 = np.mean(np.sort(qry_hsim_fit, axis=1)[:, -kk:], axis=1)
    sg_max = np.max(qry_gsim_fit, axis=1)
    return np.column_stack([sh_max, sh_top5, sg_max, s_leaf_mean]).astype(np.float64)


def stratum_host_balanced_weights(sh_max: np.ndarray, h_ids: np.ndarray) -> np.ndarray:
    _, inv_h = np.unique(h_ids, return_inverse=True)
    h_cnts = np.bincount(inv_h)
    base_w = 1.0 / h_cnts[inv_h]
    bins = [sh_max < 0.35, (sh_max >= 0.35) & (sh_max < 0.65), sh_max >= 0.65]
    active = [m for m in bins if int(np.sum(m)) >= 12]
    if len(active) <= 1:
        return base_w * (len(sh_max) / max(float(np.sum(base_w)), 1e-12))
    sw = np.zeros(len(sh_max), dtype=np.float64)
    share = 1.0 / len(active)
    for m in active:
        sw[m] = base_w[m] * (share / max(float(np.sum(base_w[m])), 1e-12))
    if np.any(sw == 0.0):
        rem = sw == 0.0
        sw[rem] = base_w[rem] / max(float(np.sum(base_w)), 1e-12)
    return sw * (len(sh_max) / max(float(np.sum(sw)), 1e-12))


def tune_leaf_dealiased_params(
    inner_records: list[dict[str, Any]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    tau_grid = [0.25, 0.35, 0.45, 0.65, 1.0]
    gamma_grid = [0.0, 0.5, 1.0, 1.5, 2.5]

    y_all = np.concatenate([r["y_val"] for r in inner_records])
    sh_all = np.concatenate([r["sh_max"] for r in inner_records])
    h_all = np.concatenate([r["h_val"] for r in inner_records])
    sw = stratum_host_balanced_weights(sh_all, h_all)

    best_lda_loss, best_lda = 1e18, (0.35, 1.0)
    best_res_loss, best_res = 1e18, (0.35, 1.0)

    for tau in tau_grid:
        for gamma in gamma_grid:
            p_lda_chunks = []
            p_res_chunks = []
            for rec in inner_records:
                w_l = np.power(np.clip(rec["s_leaf"] / tau, 0.0, 1.0), gamma)
                p_lda_chunks.append(
                    np.mean(rec["mu_leaf"] - (1.0 - w_l) * rec["delta_leaf"], axis=1)
                )
                w_rl = np.power(np.clip(rec["res_s_leaf"] / tau, 0.0, 1.0), gamma)
                w_h = np.power(np.clip(rec["sh_max"] / tau, 0.0, 1.0), gamma)
                p_res_chunks.append(
                    rec["pi_g_val"]
                    + w_h * rec["alpha_sim_val"]
                    + np.mean(w_rl * rec["res_mu_leaf"], axis=1)
                )
            p_lda = np.concatenate(p_lda_chunks)
            p_res = np.concatenate(p_res_chunks)
            loss_lda = float(np.mean(sw * ((y_all - p_lda) ** 2)))
            loss_res = float(np.mean(sw * ((y_all - p_res) ** 2)))
            if loss_lda < best_lda_loss:
                best_lda_loss, best_lda = loss_lda, (tau, gamma)
            if loss_res < best_res_loss:
                best_res_loss, best_res = loss_res, (tau, gamma)
    return best_lda, best_res


def fit_dealiased_outer_seed(
    X_pair_tr: np.ndarray,
    X_guest_tr: np.ndarray,
    y_tr: np.ndarray,
    h_tr: np.ndarray,
    X_pair_te: np.ndarray,
    X_guest_te: np.ndarray,
    te_hsim_all: np.ndarray,
    te_gsim_tr: np.ndarray,
    rf_cfg: dict[str, Any],
    grf_cfg: dict[str, Any],
    lda_params: tuple[float, float],
    res_params: tuple[float, float],
    seed: int,
    rf_workers: int = 1,
) -> dict[str, np.ndarray]:
    n_hosts_tot = te_hsim_all.shape[1]
    _, u_htr, alpha_u, alpha_full, row_hw = compute_eb_host_stats(y_tr, h_tr, n_hosts_tot, 3.0)
    y_deconf = y_tr - alpha_full[h_tr]

    est_pair = RandomForestRegressor(random_state=seed, n_jobs=rf_workers, **rf_cfg).fit(X_pair_tr, y_tr)
    grf_oob_cfg = {**grf_cfg, "n_estimators": max(120, int(grf_cfg.get("n_estimators", 300)))}
    est_g = RandomForestRegressor(random_state=seed, n_jobs=rf_workers, oob_score=True, **grf_oob_cfg).fit(
        X_guest_tr, y_deconf, sample_weight=row_hw
    )
    pi_g_tr_oob = est_g.oob_prediction_
    pi_g_tr_in = est_g.predict(X_guest_tr)
    pi_g_te = est_g.predict(X_guest_te)

    mu_leaf, delta_leaf, s_leaf = extract_forest_leaf_tensors(
        est_pair, X_pair_tr, h_tr, y_tr - pi_g_tr_in, X_pair_te, te_hsim_all
    )
    p_pair_rf = np.mean(mu_leaf, axis=1)
    sd_tree_rf = np.std(mu_leaf, axis=1, ddof=1)

    tau_l, gam_l = lda_params
    w_l = np.power(np.clip(s_leaf / tau_l, 0.0, 1.0), gam_l)
    lda_trees = mu_leaf - (1.0 - w_l) * delta_leaf
    p_lda = np.mean(lda_trees, axis=1)
    sd_tree_lda = np.std(lda_trees, axis=1, ddof=1)

    r_tr = y_deconf - pi_g_tr_oob
    est_res = RandomForestRegressor(random_state=seed, n_jobs=rf_workers, **rf_cfg).fit(X_pair_tr, r_tr)
    res_mu_leaf, _, res_s_leaf = extract_forest_leaf_tensors(
        est_res, X_pair_tr, h_tr, r_tr, X_pair_te, te_hsim_all
    )
    te_hsim_tr = te_hsim_all[:, u_htr]
    sh_max = np.max(te_hsim_tr, axis=1)
    kk = min(5, len(u_htr))
    top_i = np.argpartition(-te_hsim_tr, kk - 1, axis=1)[:, :kk]
    top_s = np.take_along_axis(te_hsim_tr, top_i, axis=1)
    wk = np.power(np.clip(top_s, 0.0, 1.0), 6.0) + 1e-8
    alpha_sim_te = np.sum(wk * alpha_u[top_i], axis=1) / np.sum(wk, axis=1)

    tau_r, gam_r = res_params
    w_rl = np.power(np.clip(res_s_leaf / tau_r, 0.0, 1.0), gam_r)
    w_rh = np.power(np.clip(sh_max / tau_r, 0.0, 1.0), gam_r)
    p_res = pi_g_te + w_rh * alpha_sim_te + np.mean(w_rl * res_mu_leaf, axis=1)

    z_te = compute_similarity_features_from_matrices(
        te_hsim_tr, te_gsim_tr, np.mean(s_leaf, axis=1)
    )
    return {
        "PAIR_RF": p_pair_rf,
        "PAIR_RF_tree_sd": sd_tree_rf,
        "LeafDeAliased_RF": p_lda,
        "LeafDeAliased_RF_tree_sd": sd_tree_lda,
        "DeAliased_Residual_RF": p_res,
        "z_features": z_te,
    }


def fit_convex_stack_weight(y_oof: np.ndarray, p_rf_oof: np.ndarray, p_afp_oof: np.ndarray) -> float:
    diff = p_rf_oof - p_afp_oof
    denom = float(np.sum(diff * diff))
    if denom <= 1e-12:
        return 0.5
    return float(np.clip(np.sum((y_oof - p_afp_oof) * diff) / denom, 0.0, 1.0))


def fit_inductive_ood_gate(
    Z_oof: np.ndarray,
    y_oof: np.ndarray,
    p_rf_oof: np.ndarray,
    p_afp_oof: np.ndarray,
    fold_ids: np.ndarray,
    h_ids: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    z_center = np.array([0.40, 0.35, 0.50, 0.30], dtype=np.float64)
    Zc = Z_oof - z_center[None, :]
    bounds = [(0.0, 18.0), (0.0, 18.0), (-12.0, 0.0), (0.0, 18.0), (-10.0, 10.0)]
    sw_all = stratum_host_balanced_weights(Z_oof[:, 0], h_ids)

    def _fit_sub(zc_s: np.ndarray, y_s: np.ndarray, rf_s: np.ndarray, afp_s: np.ndarray, sw_s: np.ndarray, reg: float) -> np.ndarray:
        diff = rf_s - afp_s

        def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            logits = zc_s @ params[:4] + params[4]
            alpha = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            err = afp_s + alpha * diff - y_s
            weighted_err = sw_s * err
            loss = np.mean(weighted_err * err) + reg * np.sum(params[:4] ** 2)
            grad_logits = (2.0 / len(y_s)) * weighted_err * diff * alpha * (1.0 - alpha)
            grad_logits[np.abs(logits) >= 20.0] = 0.0
            grad = np.r_[zc_s.T @ grad_logits + 2.0 * reg * params[:4], np.sum(grad_logits)]
            return float(loss), grad

        best_res = None
        for x0 in ([4.0, 2.0, -1.0, 4.0, 0.0], [0.5, 0.5, 0.0, 0.5, 0.2]):
            res = minimize(obj, x0=np.array(x0, dtype=np.float64), method="L-BFGS-B", bounds=bounds, jac=True)
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        return best_res.x

    u_folds = np.unique(fold_ids)
    reg_grid = [1e-4, 1e-3, 1e-2, 5e-2, 2e-1]
    best_cv, best_reg = 1e18, 1e-2
    for reg in reg_grid:
        oof_gate = np.zeros_like(y_oof)
        for fk in u_folds:
            m_va = fold_ids == fk
            m_tr = ~m_va
            sw_tr = stratum_host_balanced_weights(Z_oof[m_tr, 0], h_ids[m_tr])
            theta = _fit_sub(Zc[m_tr], y_oof[m_tr], p_rf_oof[m_tr], p_afp_oof[m_tr], sw_tr, reg)
            al_v = 1.0 / (1.0 + np.exp(-np.clip(Zc[m_va] @ theta[:4] + theta[4], -20.0, 20.0)))
            oof_gate[m_va] = al_v * p_rf_oof[m_va] + (1.0 - al_v) * p_afp_oof[m_va]
        cv_loss = float(np.mean(sw_all * ((y_oof - oof_gate) ** 2)))
        if cv_loss < best_cv:
            best_cv, best_reg = cv_loss, reg

    theta_fin = _fit_sub(Zc, y_oof, p_rf_oof, p_afp_oof, sw_all, best_reg)
    return theta_fin[:4], float(theta_fin[4]), z_center


def apply_inductive_ood_gate(
    Z_qry: np.ndarray,
    p_rf_qry: np.ndarray,
    p_afp_qry: np.ndarray,
    w: np.ndarray,
    b: float,
    z_center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.clip((Z_qry - z_center[None, :]) @ w + b, -20.0, 20.0)
    alpha = 1.0 / (1.0 + np.exp(-logits))
    return alpha * p_rf_qry + (1.0 - alpha) * p_afp_qry, alpha


def conformal_quantile(scores: np.ndarray, alpha_miscov: float) -> float:
    n = len(scores)
    if n == 0:
        return float("nan")
    rank = int(math.ceil((n + 1) * (1.0 - alpha_miscov)))
    if rank > n:
        return math.inf
    rank = max(rank, 1)
    sorted_s = np.sort(scores)
    return float(sorted_s[rank - 1])


def fit_local_scale_model(abs_res: np.ndarray, U_cov: np.ndarray) -> np.ndarray:
    bounds = [(0.15, 5.0), (0.0, 6.0), (0.0, 6.0), (0.0, 6.0)]
    X_design = np.column_stack([np.ones(len(abs_res)), U_cov])

    def obj(theta: np.ndarray) -> float:
        sigma = np.maximum(X_design @ theta, 0.10)
        return float(np.mean(np.log(sigma) + abs_res / sigma)) + 1e-3 * float(np.sum(theta[1:] ** 2))

    init_s0 = max(0.20, float(np.median(abs_res)) * 0.8)
    res = minimize(
        obj,
        x0=np.array([init_s0, 0.3, 0.2, 0.5], dtype=np.float64),
        method="L-BFGS-B",
        bounds=bounds,
    )
    return res.x


def compute_conformal_halfwidths(
    abs_res_oof: np.ndarray,
    U_oof: np.ndarray,
    fold_ids_oof: np.ndarray,
    U_test: np.ndarray,
    sd_seed_test: np.ndarray,
    alpha_miscov: float,
) -> dict[str, np.ndarray]:
    q_unw = conformal_quantile(abs_res_oof, alpha_miscov)
    hw_unw = np.full(len(U_test), q_unw, dtype=np.float64)

    oof_scales = np.zeros(len(abs_res_oof), dtype=np.float64)
    u_folds = np.unique(fold_ids_oof)
    for fk in u_folds:
        m_va = fold_ids_oof == fk
        m_tr = ~m_va
        theta_k = fit_local_scale_model(abs_res_oof[m_tr], U_oof[m_tr])
        X_va = np.column_stack([np.ones(int(np.sum(m_va))), U_oof[m_va]])
        oof_scales[m_va] = np.maximum(X_va @ theta_k, 0.10)

    scaled_scores = abs_res_oof / oof_scales
    q_sim = conformal_quantile(scaled_scores, alpha_miscov)
    theta_full = fit_local_scale_model(abs_res_oof, U_oof)
    X_te = np.column_stack([np.ones(len(U_test)), U_test])
    sigma_te = np.maximum(X_te @ theta_full, 0.10)
    hw_sim = q_sim * sigma_te

    z_gauss = float(norm.ppf(1.0 - 0.5 * alpha_miscov))
    hw_gauss = z_gauss * np.maximum(sd_seed_test, 1e-6)
    return {
        "Unweighted_Cold_Conformal": hw_unw,
        "Similarity_Weighted_Cold_Conformal": hw_sim,
        "Naive_5Seed_Gaussian_SD": hw_gauss,
    }


def evaluate_intervals(
    y_true: np.ndarray, y_pred: np.ndarray, half_width: np.ndarray, alpha_miscov: float
) -> dict[str, float]:
    lo = y_pred - half_width
    hi = y_pred + half_width
    covered = (y_true >= lo) & (y_true <= hi)
    under = np.maximum(lo - y_true, 0.0)
    over = np.maximum(y_true - hi, 0.0)
    winkler = 2.0 * half_width + (2.0 / alpha_miscov) * (under + over)
    picp = float(np.mean(covered)) if len(covered) else np.nan
    med_hw = float(np.median(half_width)) if len(half_width) else np.nan
    mean_hw = float(np.mean(half_width)) if len(half_width) else np.nan
    ws_mean = float(np.mean(winkler)) if len(winkler) else np.nan
    return {
        "nominal_coverage_pct": 100.0 * (1.0 - alpha_miscov),
        "empirical_coverage_pct": 100.0 * picp,
        "coverage_error_pct": 100.0 * (picp - (1.0 - alpha_miscov)),
        "median_half_width_log10Ka": med_hw,
        "mean_half_width_log10Ka": mean_hw,
        "median_half_width_kcal_mol": med_hw * KCAL_PER_LOG10_KA,
        "mean_half_width_kcal_mol": mean_hw * KCAL_PER_LOG10_KA,
        "winkler_score_log10Ka": ws_mean,
        "winkler_score_kcal_mol": ws_mean * KCAL_PER_LOG10_KA,
    }


def load_afp_oof(path: str, inner: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    expected_rows = np.concatenate([val for _, val in inner])
    expected_folds = np.repeat(np.arange(INNER_K), [len(val) for _, val in inner])
    with np.load(path) as cache:
        preds = cache["oof_preds"]
        if not (
            len(inner) == INNER_K
            and np.array_equal(cache["val_indices"], expected_rows)
            and np.array_equal(cache["val_fold_ids"], expected_folds)
            and preds.shape == (len(SEEDS), len(expected_rows))
            and np.all(np.isfinite(preds))
        ):
            raise RuntimeError(f"Invalid inner-fold prediction cache: {path}")
    return preds


def interval_columns(fold_result: dict[str, Any], model: str) -> dict[str, np.ndarray]:
    labels = ["naive_5seed_sd", "unweighted_conformal", "sim_weighted_conformal"]
    return {
        f"hw{nominal}_{label}": fold_result["conformal_hw"].get(
            (model, alpha, method), np.full(len(fold_result["te"]), np.nan),
        )
        for nominal, alpha in [(90, 0.10), (80, 0.20)]
        for label, method in zip(labels, UNCERTAINTY_METHODS)
    }


def convex_oof_predictions(
    y: np.ndarray, rf: np.ndarray, afp: np.ndarray, folds: np.ndarray
) -> np.ndarray:
    pred = np.empty_like(rf)
    for fold in np.unique(folds):
        val = folds == fold
        weight = fit_convex_stack_weight(y[~val], rf[~val], afp[~val])
        pred[val] = weight * rf[val] + (1.0 - weight) * afp[val]
    return pred


def _evaluate_one_outer_fold(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        sp,
        data_arrays,
        rf_cfg,
        grf_cfg,
        outer_base_preds,
        afp_tm_npz_path,
        afp_gate_npz_path,
    ) = args

    y = data_arrays["y"]
    X_pair = data_arrays["X_pair"]
    X_guest = data_arrays["X_guest"]
    hi = data_arrays["host_index"]
    gi = data_arrays["guest_index"]
    ch = data_arrays["ch"]
    cg = data_arrays["cg"]
    HSim = data_arrays["HostSim"]
    GSim = data_arrays["GuestSim"]

    tr, te = sp["train"], sp["test"]
    regime = sp["regime"]
    fold_id = sp["fold_id"]

    tm_kind = task_matched_kind(regime)
    gt_kind = gate_inner_kind(regime)
    in_tm = build_inner_splits_by_kind(tm_kind, tr, ch, cg, INNER_K)
    in_gt = in_tm if gt_kind == tm_kind else build_inner_splits_by_kind(gt_kind, tr, ch, cg, INNER_K)

    afp_tm = load_afp_oof(afp_tm_npz_path, in_tm)
    afp_gt = afp_tm if gt_kind == tm_kind else load_afp_oof(afp_gate_npz_path, in_gt)

    def build_inner_rf_pack(inner_splits: list[tuple[np.ndarray, np.ndarray]]):
        fast_rf = {**rf_cfg, "n_estimators": 150}
        fast_grf = {**grf_cfg, "n_estimators": 120}
        records_s0 = []
        val_idx_all = np.concatenate([iv for _, iv in inner_splits]).astype(np.int64)
        fold_ids_all = np.concatenate(
            [np.full(len(iv), k, dtype=np.int64) for k, (_, iv) in enumerate(inner_splits)]
        )
        rf_oof_5 = np.zeros((len(SEEDS), len(val_idx_all)), dtype=np.float64)
        rf_treesd_oof_5 = np.zeros((len(SEEDS), len(val_idx_all)), dtype=np.float64)
        z_oof_s0_chunks = []
        inner_tree_models: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [
            [] for _ in SEEDS
        ]

        offset = 0
        for k, (it, iv) in enumerate(inner_splits):
            n_v = len(iv)
            sl = slice(offset, offset + n_v)
            offset += n_v
            u_hit = np.unique(hi[it])
            u_git = np.unique(gi[it])
            iv_hsim_all = HSim[hi[iv]]
            iv_hsim_it = iv_hsim_all[:, u_hit]
            iv_gsim_it = GSim[np.ix_(gi[iv], u_git)]
            sh_max_iv = np.max(iv_hsim_it, axis=1)

            _, u_h_eb, alpha_u_eb, alpha_full_eb, row_hw_eb = compute_eb_host_stats(
                y[it], hi[it], HSim.shape[0], 3.0
            )
            y_deconf_it = y[it] - alpha_full_eb[hi[it]]
            kk_h = min(5, len(u_h_eb))
            top_i = np.argpartition(-iv_hsim_all[:, u_h_eb], kk_h - 1, axis=1)[:, :kk_h]
            top_s = np.take_along_axis(iv_hsim_all[:, u_h_eb], top_i, axis=1)
            wk = np.power(np.clip(top_s, 0.0, 1.0), 6.0) + 1e-8
            alpha_sim_iv = np.sum(wk * alpha_u_eb[top_i], axis=1) / np.sum(wk, axis=1)

            for si, s in enumerate(SEEDS):
                est_g = RandomForestRegressor(
                    random_state=s, n_jobs=1, oob_score=True, **fast_grf
                ).fit(X_guest[it], y_deconf_it, sample_weight=row_hw_eb)
                pi_g_in = est_g.predict(X_guest[it])
                pi_g_iv = est_g.predict(X_guest[iv])
                est_p = RandomForestRegressor(random_state=s, n_jobs=1, **fast_rf).fit(
                    X_pair[it], y[it]
                )
                ml, dl, slf = extract_forest_leaf_tensors(
                    est_p, X_pair[it], hi[it], y[it] - pi_g_in, X_pair[iv], iv_hsim_all
                )
                rf_oof_5[si, sl] = np.mean(ml, axis=1)
                rf_treesd_oof_5[si, sl] = np.std(ml, axis=1, ddof=1)
                inner_tree_models[si].append((ml, dl, slf, iv_hsim_it, iv_gsim_it))

                if si == 0:
                    r_it = y_deconf_it - est_g.oob_prediction_
                    est_r = RandomForestRegressor(random_state=0, n_jobs=1, **fast_rf).fit(
                        X_pair[it], r_it
                    )
                    rml, _, rslf = extract_forest_leaf_tensors(
                        est_r, X_pair[it], hi[it], r_it, X_pair[iv], iv_hsim_all
                    )
                    records_s0.append(
                        {
                            "y_val": y[iv],
                            "h_val": hi[iv],
                            "sh_max": sh_max_iv,
                            "mu_leaf": ml,
                            "delta_leaf": dl,
                            "s_leaf": slf,
                            "pi_g_val": pi_g_iv,
                            "alpha_sim_val": alpha_sim_iv,
                            "res_mu_leaf": rml,
                            "res_s_leaf": rslf,
                        }
                    )
                    z_oof_s0_chunks.append(
                        compute_similarity_features_from_matrices(
                            iv_hsim_it, iv_gsim_it, np.mean(slf, axis=1)
                        )
                    )

        return {
            "val_indices": val_idx_all,
            "fold_ids": fold_ids_all,
            "rf_oof_5": rf_oof_5,
            "rf_treesd_oof_5": rf_treesd_oof_5,
            "records_s0": records_s0,
            "z_oof": np.vstack(z_oof_s0_chunks),
            "inner_tree_models": inner_tree_models,
        }

    gt_pack = build_inner_rf_pack(in_gt)
    tm_pack = gt_pack if gt_kind == tm_kind else build_inner_rf_pack(in_tm)

    lda_params, res_params = tune_leaf_dealiased_params(gt_pack["records_s0"])

    def eval_lda_oof_5(pack: dict[str, Any], params: tuple[float, float]):
        tau, gam = params
        n_tot = len(pack["val_indices"])
        lda_5 = np.zeros((len(SEEDS), n_tot), dtype=np.float64)
        lda_tsd_5 = np.zeros((len(SEEDS), n_tot), dtype=np.float64)
        for si in range(len(SEEDS)):
            off = 0
            for ml, dl, slf, _, _ in pack["inner_tree_models"][si]:
                nv = ml.shape[0]
                wl = np.power(np.clip(slf / tau, 0.0, 1.0), gam)
                lt = ml - (1.0 - wl) * dl
                lda_5[si, off : off + nv] = np.mean(lt, axis=1)
                lda_tsd_5[si, off : off + nv] = np.std(lt, axis=1, ddof=1)
                off += nv
        return lda_5, lda_tsd_5

    lda_gt_5, lda_gt_tsd_5 = eval_lda_oof_5(gt_pack, lda_params)
    lda_tm_5, lda_tm_tsd_5 = (lda_gt_5, lda_gt_tsd_5) if gt_kind == tm_kind else eval_lda_oof_5(tm_pack, lda_params)

    te_hsim_all = HSim[hi[te]]
    u_git_outer = np.unique(gi[tr])
    te_gsim_tr = GSim[np.ix_(gi[te], u_git_outer)]

    outer_preds: dict[str, np.ndarray] = {
        "PAIR_RF": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "LeafDeAliased_RF": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "DeAliased_Residual_RF": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "Convex_Inner_Stack": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "Inductive_OOD_Gate": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "Inductive_DeAliased_Gate": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "AttentiveFP": outer_base_preds["AttentiveFP"],
    }
    outer_tree_sd = {
        "PAIR_RF": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
        "LeafDeAliased_RF": np.zeros((len(SEEDS), len(te)), dtype=np.float64),
    }
    outer_gate_alpha = np.zeros((len(SEEDS), len(te)), dtype=np.float64)
    outer_dealiased_gate_alpha = np.zeros((len(SEEDS), len(te)), dtype=np.float64)
    z_te_5 = []

    y_tm = y[tm_pack["val_indices"]]
    y_gt = y[gt_pack["val_indices"]]
    h_gt = hi[gt_pack["val_indices"]]

    gate_oof_tm_5 = np.zeros_like(tm_pack["rf_oof_5"])
    dgate_oof_tm_5 = np.zeros_like(tm_pack["rf_oof_5"])
    conv_oof_tm_5 = np.zeros_like(tm_pack["rf_oof_5"])
    max_frozen_rf_diff = 0.0

    for si, s in enumerate(SEEDS):
        out_s = fit_dealiased_outer_seed(
            X_pair[tr],
            X_guest[tr],
            y[tr],
            hi[tr],
            X_pair[te],
            X_guest[te],
            te_hsim_all,
            te_gsim_tr,
            rf_cfg,
            grf_cfg,
            lda_params,
            res_params,
            s,
        )
        local_diff = float(np.max(np.abs(out_s["PAIR_RF"] - outer_base_preds["PAIR_RF"][si])))
        max_frozen_rf_diff = max(max_frozen_rf_diff, local_diff)

        outer_preds["PAIR_RF"][si] = out_s["PAIR_RF"]
        outer_preds["LeafDeAliased_RF"][si] = out_s["LeafDeAliased_RF"]
        outer_preds["DeAliased_Residual_RF"][si] = out_s["DeAliased_Residual_RF"]
        outer_tree_sd["PAIR_RF"][si] = out_s["PAIR_RF_tree_sd"]
        outer_tree_sd["LeafDeAliased_RF"][si] = out_s["LeafDeAliased_RF_tree_sd"]
        z_te_5.append(out_s["z_features"])

        a_conv = fit_convex_stack_weight(y_tm, tm_pack["rf_oof_5"][si], afp_tm[si])
        outer_preds["Convex_Inner_Stack"][si] = (
            a_conv * out_s["PAIR_RF"] + (1.0 - a_conv) * outer_base_preds["AttentiveFP"][si]
        )
        conv_oof_tm_5[si] = convex_oof_predictions(y_tm, tm_pack["rf_oof_5"][si], afp_tm[si], tm_pack["fold_ids"])

        w_g, b_g, zc_g = fit_inductive_ood_gate(
            gt_pack["z_oof"],
            y_gt,
            gt_pack["rf_oof_5"][si],
            afp_gt[si],
            gt_pack["fold_ids"],
            h_gt,
        )
        p_gate_te, al_te = apply_inductive_ood_gate(
            out_s["z_features"],
            out_s["PAIR_RF"],
            outer_base_preds["AttentiveFP"][si],
            w_g,
            b_g,
            zc_g,
        )
        outer_preds["Inductive_OOD_Gate"][si] = p_gate_te
        outer_gate_alpha[si] = al_te

        for fk in np.unique(tm_pack["fold_ids"]):
            m_tm_va = tm_pack["fold_ids"] == fk
            va_rows = tm_pack["val_indices"][m_tm_va]
            m_gt_keep = ~np.isin(gt_pack["val_indices"], va_rows)
            wk_g, bk_g, zck_g = fit_inductive_ood_gate(
                gt_pack["z_oof"][m_gt_keep],
                y_gt[m_gt_keep],
                gt_pack["rf_oof_5"][si, m_gt_keep],
                afp_gt[si, m_gt_keep],
                gt_pack["fold_ids"][m_gt_keep],
                h_gt[m_gt_keep],
            )
            gate_oof_tm_5[si, m_tm_va], _ = apply_inductive_ood_gate(
                tm_pack["z_oof"][m_tm_va],
                tm_pack["rf_oof_5"][si, m_tm_va],
                afp_tm[si, m_tm_va],
                wk_g,
                bk_g,
                zck_g,
            )

        w_dg, b_dg, zc_dg = fit_inductive_ood_gate(
            gt_pack["z_oof"],
            y_gt,
            lda_gt_5[si],
            afp_gt[si],
            gt_pack["fold_ids"],
            h_gt,
        )
        p_dgate_te, dal_te = apply_inductive_ood_gate(
            out_s["z_features"],
            out_s["LeafDeAliased_RF"],
            outer_base_preds["AttentiveFP"][si],
            w_dg,
            b_dg,
            zc_dg,
        )
        outer_preds["Inductive_DeAliased_Gate"][si] = p_dgate_te
        outer_dealiased_gate_alpha[si] = dal_te

        for fk in np.unique(tm_pack["fold_ids"]):
            m_tm_va = tm_pack["fold_ids"] == fk
            va_rows = tm_pack["val_indices"][m_tm_va]
            m_gt_keep = ~np.isin(gt_pack["val_indices"], va_rows)
            wk_dg, bk_dg, zck_dg = fit_inductive_ood_gate(
                gt_pack["z_oof"][m_gt_keep],
                y_gt[m_gt_keep],
                lda_gt_5[si, m_gt_keep],
                afp_gt[si, m_gt_keep],
                gt_pack["fold_ids"][m_gt_keep],
                h_gt[m_gt_keep],
            )
            dgate_oof_tm_5[si, m_tm_va], _ = apply_inductive_ood_gate(
                tm_pack["z_oof"][m_tm_va],
                lda_tm_5[si, m_tm_va],
                afp_tm[si, m_tm_va],
                wk_dg,
                bk_dg,
                zck_dg,
            )

    outer_preds["Naive_50_50"] = 0.5 * outer_preds["PAIR_RF"] + 0.5 * outer_preds["AttentiveFP"]
    z_te_mean = np.mean(np.stack(z_te_5, axis=0), axis=0)
    z_tm = tm_pack["z_oof"]
    d_h_oof = 1.0 - z_tm[:, 0]
    d_g_oof = 1.0 - z_tm[:, 2]
    d_h_te = 1.0 - z_te_mean[:, 0]
    d_g_te = 1.0 - z_te_mean[:, 2]

    conformal_models = {
        "PAIR_RF": (
            tm_pack["rf_oof_5"],
            outer_preds["PAIR_RF"],
            np.mean(tm_pack["rf_treesd_oof_5"], axis=0),
            np.mean(outer_tree_sd["PAIR_RF"], axis=0),
        ),
        "LeafDeAliased_RF": (
            lda_tm_5,
            outer_preds["LeafDeAliased_RF"],
            np.mean(lda_tm_tsd_5, axis=0),
            np.mean(outer_tree_sd["LeafDeAliased_RF"], axis=0),
        ),
        "AttentiveFP": (
            afp_tm,
            outer_preds["AttentiveFP"],
            np.std(afp_tm, axis=0, ddof=1),
            np.std(outer_preds["AttentiveFP"], axis=0, ddof=1),
        ),
        "Inductive_OOD_Gate": (
            gate_oof_tm_5,
            outer_preds["Inductive_OOD_Gate"],
            np.std(gate_oof_tm_5, axis=0, ddof=1),
            np.std(outer_preds["Inductive_OOD_Gate"], axis=0, ddof=1),
        ),
        "Inductive_DeAliased_Gate": (
            dgate_oof_tm_5,
            outer_preds["Inductive_DeAliased_Gate"],
            np.std(dgate_oof_tm_5, axis=0, ddof=1),
            np.std(outer_preds["Inductive_DeAliased_Gate"], axis=0, ddof=1),
        ),
    }
    for model, oof in [
        ("Naive_50_50", 0.5 * tm_pack["rf_oof_5"] + 0.5 * afp_tm),
        ("Convex_Inner_Stack", conv_oof_tm_5),
    ]:
        conformal_models[model] = (
            oof, outer_preds[model], np.std(oof, axis=0, ddof=1),
            np.std(outer_preds[model], axis=0, ddof=1),
        )

    conformal_hw: dict[tuple[str, float, str], np.ndarray] = {}
    for cm_name, (oof_5, te_5, sd_unc_oof, sd_unc_te) in conformal_models.items():
        oof_ens_mean = np.mean(oof_5, axis=0)
        abs_res_oof = np.abs(y_tm - oof_ens_mean)
        sd_seed_te = np.std(te_5, axis=0, ddof=1)
        U_oof = np.column_stack([d_h_oof, d_g_oof, sd_unc_oof])
        U_te = np.column_stack([d_h_te, d_g_te, sd_unc_te])
        for alpha_miscov in [0.10, 0.20]:
            hw_map = compute_conformal_halfwidths(
                abs_res_oof, U_oof, tm_pack["fold_ids"], U_te, sd_seed_te, alpha_miscov
            )
            for unc_method, hw_arr in hw_map.items():
                conformal_hw[(cm_name, alpha_miscov, unc_method)] = hw_arr

    return {
        "fold_id": fold_id,
        "regime": regime,
        "fold_index": sp["fold_index"],
        "te": te,
        "lda_params": lda_params,
        "res_params": res_params,
        "outer_preds": outer_preds,
        "outer_gate_alpha": outer_gate_alpha,
        "outer_dealiased_gate_alpha": outer_dealiased_gate_alpha,
        "z_te_mean": z_te_mean,
        "conformal_hw": conformal_hw,
        "max_frozen_rf_diff": max_frozen_rf_diff,
    }


def select_guests_maximin(
    k: int,
    cand_guests: np.ndarray,
    distances: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = [int(rng.integers(0, len(cand_guests)))]
    min_d = distances[chosen[0]].copy()
    min_d[chosen[0]] = -1.0
    for _ in range(1, k):
        ties = np.flatnonzero(min_d >= np.max(min_d) - 1e-6)
        nxt = int(rng.choice(ties))
        chosen.append(nxt)
        min_d = np.minimum(min_d, distances[nxt])
        min_d[chosen] = -1.0
    return cand_guests[np.array(chosen, dtype=np.int64)]


def fit_apply_ridge_slope1(
    x_cal: np.ndarray, y_cal: np.ndarray, x_ev: np.ndarray, lam: float = 2.0
) -> np.ndarray:
    xm = np.mean(x_cal, axis=-1, keepdims=True)
    ym = np.mean(y_cal)
    dx = x_cal - xm
    dy = y_cal - ym
    sxx = np.sum(dx * dx, axis=-1, keepdims=True)
    sxy = np.sum(dx * dy, axis=-1, keepdims=True)
    beta = (sxy + lam) / (sxx + lam)
    return ym + beta * (x_ev - xm)


def append_interval_rows(
    rows: list[dict[str, Any]],
    scope: str,
    cohort: str,
    model: str,
    y: np.ndarray,
    pred: np.ndarray,
    similarity: np.ndarray,
    widths: dict[tuple[float, str], np.ndarray],
    draw_count: int = 1,
) -> None:
    for stratum, mask in [
        ("overall", np.ones(len(y), dtype=bool)),
        ("s_lt_0.4", similarity < 0.4),
        ("s_0.4_to_lt_0.6", (similarity >= 0.4) & (similarity < 0.6)),
        ("s_ge_0.6", similarity >= 0.6),
    ]:
        for (alpha, method), width in widths.items():
            rows.append({
                "scope": scope,
                "regime_or_cohort": cohort,
                "similarity_stratum": stratum,
                "calibration_state": "zero_shot_inductive" if draw_count == 1 else "after_k10_maximin_ridge",
                "n_eval": int(np.sum(mask)),
                "n_draws": draw_count,
                "model": model,
                "uncertainty_method": method,
                **evaluate_intervals(y[mask], pred[mask], width[mask], alpha),
            })


def evaluate_fewshot_cohort(
    fewshot_rows: list[dict[str, Any]],
    conformal_rows: list[dict[str, Any]],
    scope: str,
    cohort: str,
    y: np.ndarray,
    guest_groups: np.ndarray,
    guest_rep: dict[Any, int],
    guest_sim: np.ndarray,
    similarity: np.ndarray,
    predictions: dict[str, np.ndarray],
    widths: dict[tuple[str, float, str], np.ndarray],
    seed_base: int,
    seed_step: int,
    include_random: bool,
) -> None:
    guests = np.unique(guest_groups)
    guest_rows = {g: np.flatnonzero(guest_groups == g) for g in guests}
    representatives = np.array([guest_rep[g] for g in guests], dtype=np.int64)
    distances = 1.0 - guest_sim[np.ix_(representatives, representatives)]
    for k in (5, 10):
        rng = np.random.default_rng(seed_base + k * seed_step)
        for design in (["fp_maximin", "random"] if include_random else ["fp_maximin"]):
            draws = []
            if len(guests) > k:
                for _ in range(1500):
                    chosen = (
                        select_guests_maximin(k, guests, distances, rng)
                        if design == "fp_maximin" else rng.choice(guests, size=k, replace=False)
                    )
                    cal = np.array([rng.choice(guest_rows[g]) for g in chosen], dtype=np.int64)
                    ev = np.flatnonzero(~np.isin(guest_groups, chosen))
                    draws.append((cal, ev))
            sizes = [len(ev) for _, ev in draws]
            for model in CONFORMAL_MODELS:
                preds = predictions[model]
                ensemble = np.mean(preds, axis=0)
                stacked = np.vstack([preds, ensemble])
                row = {
                    "scope": scope,
                    "cohort": cohort,
                    "k_labels": k,
                    "design": design,
                    "estimator": "ridge_slope1",
                    "model": model,
                    "n_guest_groups": len(guests),
                    "n_draws": len(draws),
                    "status": "evaluated" if draws else "insufficient_guest_groups",
                    "raw_r2_5seed_mean": float(np.mean([std_r2(y, p) for p in preds])),
                }
                if not draws:
                    fewshot_rows.append(row)
                    continue

                r2 = np.full((len(draws), len(SEEDS)), np.nan)
                mae = np.empty_like(r2)
                interval_indices, interval_centers = [], []
                for i, (cal, ev) in enumerate(draws):
                    adjusted = fit_apply_ridge_slope1(stacked[:, cal], y[cal], stacked[:, ev])
                    residual = y[ev] - adjusted[:-1]
                    total = np.sum((y[ev] - np.mean(y[ev])) ** 2)
                    if total > 1e-12:
                        r2[i] = 1.0 - np.sum(residual ** 2, axis=1) / total
                    mae[i] = np.mean(np.abs(residual), axis=1)
                    if k == 10 and design == "fp_maximin" and i < 400:
                        interval_indices.append(ev)
                        interval_centers.append(adjusted[-1])

                valid_r2 = r2[np.isfinite(r2[:, 0])]
                seed0_r2 = valid_r2[:, 0]
                r2_5mean = np.mean(valid_r2, axis=1)
                fewshot_rows.append({
                    **row,
                    "n_draws_r2_defined": len(valid_r2),
                    "n_eval_min": min(sizes),
                    "n_eval_median": float(np.median(sizes)),
                    "n_eval_max": max(sizes),
                    "r2_median_seed0": float(np.median(seed0_r2)) if len(seed0_r2) else np.nan,
                    "r2_median_5seed_mean": float(np.median(r2_5mean)) if len(r2_5mean) else np.nan,
                    "r2_p10_seed0": float(np.percentile(seed0_r2, 10)) if len(seed0_r2) else np.nan,
                    "r2_q25_seed0": float(np.percentile(seed0_r2, 25)) if len(seed0_r2) else np.nan,
                    "r2_q75_seed0": float(np.percentile(seed0_r2, 75)) if len(seed0_r2) else np.nan,
                    "r2_p_gt_0_seed0": float(np.mean(seed0_r2 > 0)) if len(seed0_r2) else np.nan,
                    "mae_median_seed0": float(np.median(mae[:, 0])),
                    "mae_median_5seed_mean": float(np.median(np.mean(mae, axis=1))),
                })
                if interval_indices:
                    idx = np.concatenate(interval_indices)
                    append_interval_rows(
                        conformal_rows, scope, cohort, model, y[idx], np.concatenate(interval_centers),
                        similarity[idx], {(a, method): width[idx] for (m, a, method), width in widths.items() if m == model},
                        draw_count=len(interval_indices),
                    )


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def write_conformal_report(
    out_dir: Path,
    internal: pd.DataFrame,
    external: pd.DataFrame,
    fewshot: pd.DataFrame,
    conformal: pd.DataFrame,
    external_overlap: dict[str, tuple[int, int]],
    n_outer_folds: int,
    max_frozen_rf_diff: float,
    historical_ext_rf_r2: float,
) -> None:
    current_ext_rf_r2 = external.loc[
        (external["external_cohort"] == "ext_itc_pair_disjoint_all_81") & (external["model"] == "PAIR_RF"), "r2_mean",
    ].iloc[0]
    lines = [
        "# Conformal and Calibration · OOD gating and inner-cold conformal intervals", "",
        "**PASS · Stage 1 execution.** The result tables below compare the specified methods on matched evaluation rows.", "",
        "## Fit and evaluation boundaries", "",
        f"- All {n_outer_folds} outer folds had zero train/test row overlap. Canonical identity checks enforced the designated cold axis.",
        "- Each forest shrinkage grid and fitted gate used four inner cold folds of its training set. The constant stack used the task-matched inner folds. The row-random outer comparator used host-grouped inner folds for conformal residual calibration.",
        "- Inner AttentiveFP cache rows and fold IDs were aligned against the regenerated partitions. Frozen internal base predictions were aligned by outer fold, seed and row. The external refits used SupraBench labels only.",
        f"- All point-method comparisons and intervals share the locally refitted PAIR_RF. The largest absolute prediction difference against frozen internal PAIR_RF was {max_frozen_rf_diff:.6f} log₁₀ Kₐ. On external n=81, the local and historical PAIR_RF R² values were {current_ext_rf_r2:.6f} and {historical_ext_rf_r2:.6f}.",
        "- The residual quantiles and the local scale fits used inner validation residuals. The evaluation labels entered only scoring and the explicitly labeled Maximin ridge recentering. Every selected calibration guest was excluded from that draw’s evaluation rows.",
        "- External chemistry overlap was checked against the matching training regime. The all-ITC diagnostic includes overlaps with full SupraBench training.", "",
        *markdown_table(["External check", "Overlapping rows", "Cohort rows"], [
            [name, str(overlap), str(n)] for name, (overlap, n) in external_overlap.items()
        ]),
        "## Point prediction", "",
        "Cells give R² / MAE (log₁₀ Kₐ). Zero-shot values are means over five seeds. Maximin values are medians across 1,500 paired draws of per-draw five-seed means. The calibration selects one label per guest and fits an intercept and a slope penalized toward 1 (λ = 2). Post-calibration n is the median and range of remaining rows per draw.", "",
        "Canonical n counts fold appearances. Family n counts measurements. External n counts harmonized ITC complexes. Family holdouts outside the four supported families are descriptive.", "",
    ]

    def number(value: float, digits: int = 3) -> str:
        return f"{value:.{digits}f}" if np.isfinite(value) else "—"

    def metric_pair(r2: float, mae: float) -> str:
        return f"{number(r2)} / {number(mae)}"

    shots = fewshot[fewshot["design"] == "fp_maximin"]

    def point_rows(
        table: pd.DataFrame, scope: str, cohort_col: str, count_col: str,
    ) -> list[list[str]]:
        rows = []
        for cohort, entries in table[table["model"].isin(POINT_MODELS)].groupby(cohort_col, sort=False):
            raw = entries.set_index("model").loc[POINT_MODELS]
            rows.append([str(cohort), "0", str(raw[count_col].iloc[0]), *[
                metric_pair(r.r2_mean, r.mae_mean) for r in raw.itertuples()
            ]])
            matches = shots[(shots["scope"] == scope) & (shots["cohort"] == cohort)]
            for k, group in matches[matches["model"].isin(POINT_MODELS)].groupby("k_labels", sort=True):
                group = group.set_index("model").loc[POINT_MODELS]
                first = group.iloc[0]
                if first["status"] != "evaluated":
                    rows.append([str(cohort), str(k), f"— ({first['n_guest_groups']} guest groups)", *["—"] * len(POINT_MODELS)])
                    continue
                n = f"{first['n_eval_median']:g} [{first['n_eval_min']:.0f}–{first['n_eval_max']:.0f}]"
                rows.append([str(cohort), str(k), n, *[
                    metric_pair(r.r2_median_5seed_mean, r.mae_median_5seed_mean) for r in group.itertuples()
                ]])
        return rows

    point_headers = ["Cohort or aggregation", "k", "n eval", *POINT_MODELS]
    canon = internal[internal["regime"] != "family_cold"].copy()
    canon["cohort"] = canon["regime"] + " / " + canon["unit"]
    lines += ["### Canonical splits", "", *markdown_table(point_headers, point_rows(canon, "canonical", "cohort", "n_appearances"))]
    families = internal[internal["regime"] == "family_cold"]
    lines += ["### Family holdouts", "", *markdown_table(point_headers, point_rows(families, "family_cold", "unit", "n_appearances"))]
    lines += ["### External ITC", "", *markdown_table(point_headers, point_rows(external, "external_itc", "external_cohort", "n_complexes"))]

    lines += [
        "## Point-method falsifiers", "",
        "Offset is the mean observed minus predicted log₁₀ Kₐ. The RF allocation is the mean gate weight over the indicated rows and seeds.", "",
    ]
    falsifiers = [
        ("Internal cyclodextrin", families[families["unit"] == "cyclodextrin"]),
        ("External cyclodextrin 71", external[external["external_cohort"] == "ext_ood_cyclodextrin_all_itc_71"]),
        ("Double cold pooled", canon[(canon["regime"] == "double_cold") & (canon["unit"] == "pooled")]),
        ("Double cold equal block", canon[(canon["regime"] == "double_cold") & (canon["unit"] == "equal_block")]),
        ("Double cold s < 0.4", canon[(canon["regime"] == "double_cold") & (canon["unit"] == "low_sim_lt_0.4")]),
    ]
    comparisons = []
    for name, frame in falsifiers:
        metrics = frame.set_index("model")
        gate = metrics.loc["Inductive_OOD_Gate"]
        comparisons.append([
            name,
            number(gate.r2_mean - metrics.loc["Naive_50_50", "r2_mean"]),
            number(gate.r2_mean - metrics.loc["Convex_Inner_Stack", "r2_mean"]),
            number(gate.r2_mean - metrics.loc["AttentiveFP", "r2_mean"]),
            number(metrics.loc["PAIR_RF", "signed_offset_mean"]),
            number(metrics.loc["Naive_50_50", "signed_offset_mean"]),
            number(gate.signed_offset_mean),
            number(gate.mean_gate_alpha),
        ])
    lines += markdown_table(
        ["Regime", "Gate ΔR² vs 50/50", "Gate ΔR² vs stack", "Gate ΔR² vs AFP", "RF offset", "50/50 offset", "Gate offset", "Gate RF weight"],
        comparisons,
    )

    lines += [
        "## Uncertainty calibration", "",
        "Gaussian intervals use the five-seed sample SD. Homoscedastic intervals use the finite-rank absolute-residual quantile. Locally scaled intervals normalize residuals by a fitted scale using host distance, guest distance and model dispersion. All widths use the five-seed ensemble center.", "",
        "The conformal-style methods pool inner-fold residuals and apply the quantile to refitted predictors. The nominal percentages are empirical targets under cold and external shift. Maximin recentering retains the inner-trained widths, and its statistics pool held-out appearances across the first 400 draws.", "",
        f"Similarity is the largest mean host and guest fingerprint similarity to any single training pair. Half-width conversion uses RT ln(10) at {T_STD_K:.2f} K ({KCAL_PER_LOG10_KA:.6f} kcal mol⁻¹ per log₁₀ unit). Each cell gives PICP % / median half-width (log₁₀ Kₐ) / median half-width (kcal mol⁻¹) / mean Winkler (log₁₀ Kₐ). A dash marks an empty stratum. The complete 80% results and Winkler in both units are in [the uncertainty CSV](conformal_coverage_summary.csv).", "",
    ]
    ninety = conformal[conformal["nominal_coverage_pct"] == 90.0]
    for model in CONFORMAL_MODELS:
        lines += [f"<details><summary>90% intervals · {model}</summary>", ""]
        rows = []
        per_model = ninety[ninety["model"] == model]
        by = ["scope", "regime_or_cohort", "calibration_state", "similarity_stratum"]
        for (scope, cohort, state, stratum), group in per_model.groupby(by, sort=False):
            ordered = group.set_index("uncertainty_method").loc[UNCERTAINTY_METHODS]
            cells = []
            for r in ordered.itertuples():
                cells.append(" / ".join([
                    number(r.empirical_coverage_pct, 1), number(r.median_half_width_log10Ka),
                    number(r.median_half_width_kcal_mol), number(r.winkler_score_log10Ka),
                ]) if r.n_eval else "—")
            label = "k=10 ridge" if state == "after_k10_maximin_ridge" else "zero shot"
            rows.append([f"{scope} / {cohort}", label, stratum, str(ordered["n_eval"].iloc[0]), *cells])
        lines += markdown_table(["Cohort", "State", "Stratum", "n eval", "Gaussian SD", "Homoscedastic", "Similarity local"], rows)
        lines += ["</details>", ""]

    lines += [
        "## Artifacts", "",
        "- [Internal performance](blending_gating_internal_summary.csv)",
        "- [External ITC performance](blending_gating_external_summary.csv)",
        "- [Maximin and reference random-draw performance](fewshot_maximin_summary.csv)",
        "- [90% and 80% uncertainty](conformal_coverage_summary.csv)",
        "- [Canonical predictions](conformal_canonical_preds.parquet)",
        "- [Family predictions](conformal_family_preds.parquet)", "",
    ]
    atomic_write_bytes(out_dir / "CONFORMAL_AND_CALIBRATION_SUMMARY.md", "\n".join(lines).encode("utf-8"))


def run_stage_cpu_eval(
    data: dict[str, Any],
    splits: list[dict[str, Any]],
    ext_bundle: dict[str, Any],
    ext_base_preds: dict[str, np.ndarray],
    hpo_df: pd.DataFrame,
    rev_root: Path,
    cache_dir: Path,
    out_dir: Path,
    cpu_workers: int,
    scrub_root: Path,
) -> None:
    print("[Stage 3] Running CPU evaluation for Part A (Gating/De-Aliasing) & Part B (Conformal)...", flush=True)
    t0 = time.perf_counter()

    pcan_ref = pd.read_parquet(rev_root / "results/core_benchmark/results/predictions_revised_canonical.parquet")
    pfam_ref = pd.read_parquet(rev_root / "results/core_benchmark/results/predictions_revised_family.parquet")
    pall_ref = pd.concat([pcan_ref, pfam_ref], ignore_index=True)

    afp_cache_dir = cache_dir / "afp_inner"
    fold_tasks = []
    data_arrays = {
        "y": data["y"],
        "X_pair": data["X_pair"],
        "X_guest": data["X_guest"],
        "host_index": data["host_index"],
        "guest_index": data["guest_index"],
        "ch": data["ch"],
        "cg": data["cg"],
        "HostSim": data["HostSim"],
        "GuestSim": data["GuestSim"],
    }

    for sp in splits:
        fid = sp["fold_id"]
        safe_id = fid.replace("/", "__")
        rf_cfg = json.loads(
            hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "PAIR_RF")][
                "selected_config"
            ].iloc[0]
        )
        grf_cfg = json.loads(
            hpo_df[(hpo_df["fold_id"] == fid) & (hpo_df["model"] == "guest_only_RF")][
                "selected_config"
            ].iloc[0]
        )
        sub_p = pall_ref[
            (pall_ref["fold_id"] == fid) & (pall_ref["model"].isin(["PAIR_RF", "AttentiveFP"]))
        ]
        base_map: dict[str, np.ndarray] = {}
        for mn in ["PAIR_RF", "AttentiveFP"]:
            sm = sub_p[sub_p["model"] == mn]
            preds = []
            for seed in SEEDS:
                ordered = sm[sm["seed"] == seed].sort_values("row_index")
                if not np.array_equal(ordered["row_index"].to_numpy(), sp["test"]):
                    raise RuntimeError(f"Frozen {mn} prediction row mismatch on {fid}, seed {seed}")
                preds.append(ordered["y_pred"].to_numpy(dtype=np.float64))
            base_map[mn] = np.vstack(preds)
        tm_path = str(afp_cache_dir / f"{safe_id}__{task_matched_kind(sp['regime'])}.npz")
        gt_path = str(afp_cache_dir / f"{safe_id}__{gate_inner_kind(sp['regime'])}.npz")
        fold_tasks.append((sp, data_arrays, rf_cfg, grf_cfg, base_map, tm_path, gt_path))

    fold_results_map: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        futures = [pool.submit(_evaluate_one_outer_fold, task) for task in fold_tasks]
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            res = future.result()
            fold_results_map[res["fold_id"]] = res
            if completed % 5 == 0:
                print(f"  Internal {completed}/{len(fold_tasks)} folds ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(
        f"  Completed all {len(fold_results_map)} internal outer folds in {time.perf_counter()-t0:.1f}s.",
        flush=True,
    )

    sim_lookup = (
        pall_ref[(pall_ref["model"] == "sim_knn_k5") & (pall_ref["seed"] == 0)][
            ["fold_id", "row_index", "max_pair_sim"]
        ]
        .set_index(["fold_id", "row_index"])["max_pair_sim"]
    )

    new_models = [
        "Naive_50_50",
        "LeafDeAliased_RF",
        "DeAliased_Residual_RF",
        "Convex_Inner_Stack",
        "Inductive_OOD_Gate",
        "Inductive_DeAliased_Gate",
    ]
    ref_keep_models = [
        "AttentiveFP",
        "GINE",
        "ECFP_RF",
        *TUNED_NULLS_INTERNAL,
        "sim_knn_k5",
    ]

    pred_chunks = []
    for sp in splits:
        fid = sp["fold_id"]
        fres = fold_results_map[fid]
        te = fres["te"]
        z_te = fres["z_te_mean"]
        ms_arr = np.array([float(sim_lookup.loc[(fid, int(r))]) for r in te], dtype=np.float64)
        fam_raw_arr = data["family"][te]
        fam_disp_arr = np.array([FAMILY_DISPLAY[f] for f in fam_raw_arr])

        for mname in ["PAIR_RF", *new_models]:
            parr = fres["outer_preds"][mname]
            sd_seed_arr = np.std(parr, axis=0, ddof=1)
            al_arr = (
                fres["outer_gate_alpha"]
                if mname == "Inductive_OOD_Gate"
                else (
                    fres["outer_dealiased_gate_alpha"]
                    if mname == "Inductive_DeAliased_Gate"
                    else np.full_like(parr, np.nan)
                )
            )
            widths = interval_columns(fres, mname)
            for si, s in enumerate(SEEDS):
                pred_chunks.append(
                    pd.DataFrame(
                        {
                            "regime": sp["regime"],
                            "fold_id": fid,
                            "fold_index": sp["fold_index"],
                            "model": mname,
                            "seed": s,
                            "row_index": te,
                            "host_id": data["host_index"][te],
                            "guest_id": data["guest_index"][te],
                            "canonical_host_sha256": data["ch"][te],
                            "canonical_guest_sha256": data["cg"][te],
                            "y_true": data["y"][te],
                            "y_pred": parr[si],
                            "max_pair_sim": ms_arr,
                            "family_raw": fam_raw_arr,
                            "family_display": fam_disp_arr,
                            "sh_max": z_te[:, 0],
                            "sh_top5": z_te[:, 1],
                            "sg_max": z_te[:, 2],
                            "s_leaf_host": z_te[:, 3],
                            "gate_alpha": al_arr[si],
                            "seed_sd": sd_seed_arr,
                            **widths,
                        }
                    )
                )

    base_ref_sub = pall_ref[pall_ref["model"].isin(ref_keep_models)].copy()
    z_lookup_rows = []
    for sp in splits:
        fid = sp["fold_id"]
        fres = fold_results_map[fid]
        te = fres["te"]
        z_te = fres["z_te_mean"]
        for cm in ["AttentiveFP"]:
            sd_s = np.std(fres["outer_preds"][cm], axis=0, ddof=1)
            z_lookup_rows.append(
                pd.DataFrame(
                    {
                        "fold_id": fid,
                        "model": cm,
                        "row_index": te,
                        "sh_max": z_te[:, 0],
                        "sh_top5": z_te[:, 1],
                        "sg_max": z_te[:, 2],
                        "s_leaf_host": z_te[:, 3],
                        "gate_alpha": np.nan,
                        "seed_sd": sd_s,
                        **interval_columns(fres, cm),
                    }
                )
            )
    z_lookup_df = pd.concat(z_lookup_rows, ignore_index=True)
    base_ref_enriched = base_ref_sub.merge(
        z_lookup_df, on=["fold_id", "model", "row_index"], how="left"
    )
    df_all_preds = pd.concat([base_ref_enriched, *pred_chunks], ignore_index=True)

    df_can_out = df_all_preds[df_all_preds["regime"] != "family_cold"].copy()
    df_fam_out = df_all_preds[df_all_preds["regime"] == "family_cold"].copy()
    atomic_write_parquet(df_can_out, out_dir / "conformal_canonical_preds.parquet")
    atomic_write_parquet(df_fam_out, out_dir / "conformal_family_preds.parquet")

    compare_models = [
        *POINT_MODELS,
        "GINE",
        "ECFP_RF",
        "DeAliased_Residual_RF",
        "Inductive_DeAliased_Gate",
    ]

    internal_summary_rows = []
    for regime in ["host_cold", "guest_cold", "double_cold", "row_random"]:
        sub_r = df_can_out[df_can_out["regime"] == regime]
        seed_rows = []
        for s in SEEDS:
            ss = sub_r[sub_r["seed"] == s]
            null_scores = {
                nu: std_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in TUNED_NULLS_INTERNAL
            }
            best_nu = max(TUNED_NULLS_INTERNAL, key=lambda k: null_scores[k])
            best_nu_v = null_scores[best_nu]
            for m in compare_models:
                sm = ss[ss["model"] == m]
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                r2v = std_r2(yt, yp)
                seed_rows.append(
                    {
                        "seed": s,
                        "model": m,
                        "r2": r2v,
                        "mae": float(mean_absolute_error(yt, yp)),
                        "spearman": safe_spearman(yt, yp),
                        "offset": float(np.mean(yt - yp)),
                        "margin": r2v - best_nu_v,
                        "best_null": best_nu,
                        "best_null_r2": best_nu_v,
                        "gate_alpha_mean": float(np.nanmean(sm["gate_alpha"].values))
                        if sm["gate_alpha"].notna().any()
                        else np.nan,
                    }
                )
        st = pd.DataFrame(seed_rows)
        n_app = int(len(sub_r[(sub_r["seed"] == 0) & (sub_r["model"] == "PAIR_RF")]))
        for m in compare_models:
            sm = st[st["model"] == m]
            internal_summary_rows.append(
                {
                    "regime": regime,
                    "unit": "pooled",
                    "supported": True,
                    "n_appearances": n_app,
                    "model": m,
                    "r2_mean": float(sm["r2"].mean()),
                    "r2_sd": float(sm["r2"].std(ddof=1)),
                    "r2_min": float(sm["r2"].min()),
                    "r2_max": float(sm["r2"].max()),
                    "mae_mean": float(sm["mae"].mean()),
                    "spearman_mean": float(sm["spearman"].mean()),
                    "signed_offset_mean": float(sm["offset"].mean()),
                    "margin_vs_best_null_mean": float(sm["margin"].mean()),
                    "best_null_seed0": str(sm[sm["seed"] == 0]["best_null"].iloc[0]),
                    "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                    "mean_gate_alpha": float(sm["gate_alpha_mean"].mean()),
                }
            )

        if regime == "double_cold":
            blocks = sorted(sub_r["fold_id"].unique())
            eq_rows = []
            for s in SEEDS:
                ss = sub_r[sub_r["seed"] == s]
                for m in compare_models:
                    br2, bmae, brho, boff, bdm, bal = [], [], [], [], [], []
                    for bid in blocks:
                        sb = ss[ss["fold_id"] == bid]
                        bn_v = max(
                            std_r2(
                                sb[sb["model"] == nu]["y_true"].values,
                                sb[sb["model"] == nu]["y_pred"].values,
                            )
                            for nu in TUNED_NULLS_INTERNAL
                        )
                        sbm = sb[sb["model"] == m]
                        yt, yp = sbm["y_true"].values, sbm["y_pred"].values
                        rv = std_r2(yt, yp)
                        br2.append(rv)
                        bmae.append(float(mean_absolute_error(yt, yp)))
                        brho.append(safe_spearman(yt, yp))
                        boff.append(float(np.mean(yt - yp)))
                        bdm.append(rv - bn_v)
                        if sbm["gate_alpha"].notna().any():
                            bal.append(float(np.nanmean(sbm["gate_alpha"].values)))
                    eq_rows.append(
                        {
                            "seed": s,
                            "model": m,
                            "r2": float(np.mean(br2)),
                            "mae": float(np.mean(bmae)),
                            "spearman": float(np.nanmean(brho)),
                            "offset": float(np.mean(boff)),
                            "margin": float(np.mean(bdm)),
                            "pos_blocks": int(sum(v > 0 for v in bdm)),
                            "gate_alpha": float(np.mean(bal)) if bal else np.nan,
                        }
                    )
            eq_df = pd.DataFrame(eq_rows)
            for m in compare_models:
                sm = eq_df[eq_df["model"] == m]
                internal_summary_rows.append(
                    {
                        "regime": "double_cold",
                        "unit": "equal_block",
                        "supported": True,
                        "n_appearances": n_app,
                        "model": m,
                        "r2_mean": float(sm["r2"].mean()),
                        "r2_sd": float(sm["r2"].std(ddof=1)),
                        "r2_min": float(sm["r2"].min()),
                        "r2_max": float(sm["r2"].max()),
                        "mae_mean": float(sm["mae"].mean()),
                        "spearman_mean": float(sm["spearman"].mean()),
                        "signed_offset_mean": float(sm["offset"].mean()),
                        "margin_vs_best_null_mean": float(sm["margin"].mean()),
                        "best_null_seed0": "per_block_tuned_6nulls",
                        "best_null_r2_mean": float(sm["r2"].mean() - sm["margin"].mean()),
                        "pos_blocks_min": int(sm["pos_blocks"].min()),
                        "pos_blocks_max": int(sm["pos_blocks"].max()),
                        "mean_gate_alpha": float(sm["gate_alpha"].mean()),
                    }
                )

            sub_low = sub_r[sub_r["max_pair_sim"] < 0.4]
            n_low = int(len(sub_low[(sub_low["seed"] == 0) & (sub_low["model"] == "PAIR_RF")]))
            low_rows = []
            for s in SEEDS:
                ss = sub_low[sub_low["seed"] == s]
                null_sc = {
                    nu: std_r2(
                        ss[ss["model"] == nu]["y_true"].values,
                        ss[ss["model"] == nu]["y_pred"].values,
                    )
                    for nu in TUNED_NULLS_INTERNAL
                }
                bnu = max(TUNED_NULLS_INTERNAL, key=lambda k: null_sc[k])
                bnu_v = null_sc[bnu]
                for m in compare_models:
                    sm = ss[ss["model"] == m]
                    yt, yp = sm["y_true"].values, sm["y_pred"].values
                    rv = std_r2(yt, yp)
                    low_rows.append(
                        {
                            "seed": s,
                            "model": m,
                            "r2": rv,
                            "mae": float(mean_absolute_error(yt, yp)),
                            "spearman": safe_spearman(yt, yp),
                            "offset": float(np.mean(yt - yp)),
                            "margin": rv - bnu_v,
                            "best_null": bnu,
                            "best_null_r2": bnu_v,
                            "gate_alpha": float(np.nanmean(sm["gate_alpha"].values))
                            if sm["gate_alpha"].notna().any()
                            else np.nan,
                        }
                    )
            low_df = pd.DataFrame(low_rows)
            for m in compare_models:
                sm = low_df[low_df["model"] == m]
                internal_summary_rows.append(
                    {
                        "regime": "double_cold",
                        "unit": "low_sim_lt_0.4",
                        "supported": True,
                        "n_appearances": n_low,
                        "model": m,
                        "r2_mean": float(sm["r2"].mean()),
                        "r2_sd": float(sm["r2"].std(ddof=1)),
                        "r2_min": float(sm["r2"].min()),
                        "r2_max": float(sm["r2"].max()),
                        "mae_mean": float(sm["mae"].mean()),
                        "spearman_mean": float(sm["spearman"].mean()),
                        "signed_offset_mean": float(sm["offset"].mean()),
                        "margin_vs_best_null_mean": float(sm["margin"].mean()),
                        "best_null_seed0": str(sm[sm["seed"] == 0]["best_null"].iloc[0]),
                        "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                        "pos_blocks_min": np.nan,
                        "pos_blocks_max": np.nan,
                        "mean_gate_alpha": float(sm["gate_alpha"].mean()),
                    }
                )

    for f_raw in ALL_FAMILIES:
        fid = f"family_cold/{f_raw}"
        f_disp = FAMILY_DISPLAY[f_raw]
        sub_f = df_fam_out[df_fam_out["fold_id"] == fid]
        n_f = int(len(sub_f[(sub_f["seed"] == 0) & (sub_f["model"] == "PAIR_RF")]))
        f_rows = []
        for s in SEEDS:
            ss = sub_f[sub_f["seed"] == s]
            null_sc = {
                nu: std_r2(
                    ss[ss["model"] == nu]["y_true"].values,
                    ss[ss["model"] == nu]["y_pred"].values,
                )
                for nu in TUNED_NULLS_INTERNAL
            }
            bnu = max(TUNED_NULLS_INTERNAL, key=lambda k: null_sc[k])
            bnu_v = null_sc[bnu]
            for m in compare_models:
                sm = ss[ss["model"] == m]
                yt, yp = sm["y_true"].values, sm["y_pred"].values
                rv = std_r2(yt, yp)
                f_rows.append(
                    {
                        "seed": s,
                        "model": m,
                        "r2": rv,
                        "mae": float(mean_absolute_error(yt, yp)),
                        "spearman": safe_spearman(yt, yp),
                        "offset": float(np.mean(yt - yp)),
                        "margin": rv - bnu_v,
                        "best_null": bnu,
                        "best_null_r2": bnu_v,
                        "gate_alpha": float(np.nanmean(sm["gate_alpha"].values))
                        if sm["gate_alpha"].notna().any()
                        else np.nan,
                    }
                )
        st_f = pd.DataFrame(f_rows)
        for m in compare_models:
            sm = st_f[st_f["model"] == m]
            internal_summary_rows.append(
                {
                    "regime": "family_cold",
                    "unit": f_disp,
                    "supported": f_raw in SUPPORTED_FAMILIES,
                    "n_appearances": n_f,
                    "model": m,
                    "r2_mean": float(sm["r2"].mean()),
                    "r2_sd": float(sm["r2"].std(ddof=1)),
                    "r2_min": float(sm["r2"].min()),
                    "r2_max": float(sm["r2"].max()),
                    "mae_mean": float(sm["mae"].mean()),
                    "spearman_mean": float(sm["spearman"].mean()),
                    "signed_offset_mean": float(sm["offset"].mean()),
                    "margin_vs_best_null_mean": float(sm["margin"].mean()),
                    "best_null_seed0": str(sm[sm["seed"] == 0]["best_null"].iloc[0]),
                    "best_null_r2_mean": float(sm["best_null_r2"].mean()),
                    "pos_blocks_min": np.nan,
                    "pos_blocks_max": np.nan,
                    "mean_gate_alpha": float(sm["gate_alpha"].mean()),
                }
            )

    df_internal_summary = pd.DataFrame(internal_summary_rows)
    atomic_write_csv(df_internal_summary, out_dir / "blending_gating_internal_summary.csv")

    full_hpo = json.loads((cache_dir / "full_suprabench_2383_hpo.json").read_text(encoding="utf-8"))
    ext = ext_bundle["ext_df"]
    y_ext = ext_bundle["y_ext"]
    external_overlap = audit_external_holdouts(data, ext, scrub_root)

    ext_regime_specs = [
        (
            "full_suprabench_2383",
            np.arange(len(data["y"]), dtype=np.int64),
            full_hpo["PAIR_RF"]["config"],
            full_hpo["guest_only_RF"]["config"],
            str(afp_cache_dir / "full_suprabench_2383__host_grouped.npz"),
        ),
        (
            "suprabench_no_cyclodextrin_2031",
            np.where(data["family"] != "cyclodextrin")[0].astype(np.int64),
            json.loads(
                hpo_df[
                    (hpo_df["fold_id"] == "family_cold/cyclodextrin")
                    & (hpo_df["model"] == "PAIR_RF")
                ]["selected_config"].iloc[0]
            ),
            json.loads(
                hpo_df[
                    (hpo_df["fold_id"] == "family_cold/cyclodextrin")
                    & (hpo_df["model"] == "guest_only_RF")
                ]["selected_config"].iloc[0]
            ),
            str(afp_cache_dir / "family_cold__cyclodextrin__host_grouped.npz"),
        ),
        (
            "suprabench_no_cucurbituril_1650",
            np.where(data["family"] != "cucurbituril")[0].astype(np.int64),
            json.loads(
                hpo_df[
                    (hpo_df["fold_id"] == "family_cold/cucurbituril")
                    & (hpo_df["model"] == "PAIR_RF")
                ]["selected_config"].iloc[0]
            ),
            json.loads(
                hpo_df[
                    (hpo_df["fold_id"] == "family_cold/cucurbituril")
                    & (hpo_df["model"] == "guest_only_RF")
                ]["selected_config"].iloc[0]
            ),
            str(afp_cache_dir / "family_cold__cucurbituril__host_grouped.npz"),
        ),
    ]

    ext_preds_by_regime: dict[str, dict[str, np.ndarray]] = {}
    ext_conformal_by_regime: dict[str, dict[tuple[str, float, str], np.ndarray]] = {}
    ext_gate_alpha_by_regime: dict[str, dict[str, np.ndarray]] = {}
    ext_similarity_by_regime: dict[str, np.ndarray] = {}

    for reg_lbl, tr_idx, rf_c, grf_c, afp_in_path in ext_regime_specs:
        in_sp = build_inner_splits_by_kind("host_grouped", tr_idx, data["ch"], data["cg"], INNER_K)
        afp_in = load_afp_oof(afp_in_path, in_sp)
        fast_rf = {**rf_c, "n_estimators": 150}
        fast_grf = {**grf_c, "n_estimators": 120}

        val_idx_all = np.concatenate([iv for _, iv in in_sp]).astype(np.int64)
        fold_ids_all = np.concatenate(
            [np.full(len(iv), k, dtype=np.int64) for k, (_, iv) in enumerate(in_sp)]
        )
        rf_oof_5 = np.zeros((len(SEEDS), len(val_idx_all)), dtype=np.float64)
        rf_tsd_oof_5 = np.zeros((len(SEEDS), len(val_idx_all)), dtype=np.float64)
        records_s0 = []
        z_chunks = []
        inner_trees = [[] for _ in SEEDS]
        off = 0
        for k, (it, iv) in enumerate(in_sp):
            nv = len(iv)
            sl = slice(off, off + nv)
            off += nv
            u_hit = np.unique(data["host_index"][it])
            u_git = np.unique(data["guest_index"][it])
            iv_hsim_all = data["HostSim"][data["host_index"][iv]]
            iv_hsim_it = iv_hsim_all[:, u_hit]
            iv_gsim_it = data["GuestSim"][np.ix_(data["guest_index"][iv], u_git)]
            sh_max_iv = np.max(iv_hsim_it, axis=1)

            _, u_h_eb, alpha_u_eb, alpha_full_eb, row_hw_eb = compute_eb_host_stats(
                data["y"][it], data["host_index"][it], data["HostSim"].shape[0], 3.0
            )
            y_deconf_it = data["y"][it] - alpha_full_eb[data["host_index"][it]]
            kk_h = min(5, len(u_h_eb))
            top_i = np.argpartition(-iv_hsim_all[:, u_h_eb], kk_h - 1, axis=1)[:, :kk_h]
            top_s = np.take_along_axis(iv_hsim_all[:, u_h_eb], top_i, axis=1)
            wk = np.power(np.clip(top_s, 0.0, 1.0), 6.0) + 1e-8
            alpha_sim_iv = np.sum(wk * alpha_u_eb[top_i], axis=1) / np.sum(wk, axis=1)

            for si, s in enumerate(SEEDS):
                est_g = RandomForestRegressor(
                    random_state=s, n_jobs=cpu_workers, oob_score=True, **fast_grf
                ).fit(data["X_guest"][it], y_deconf_it, sample_weight=row_hw_eb)
                pi_g_in = est_g.predict(data["X_guest"][it])
                pi_g_iv = est_g.predict(data["X_guest"][iv])
                est_p = RandomForestRegressor(random_state=s, n_jobs=cpu_workers, **fast_rf).fit(
                    data["X_pair"][it], data["y"][it]
                )
                ml, dl, slf = extract_forest_leaf_tensors(
                    est_p,
                    data["X_pair"][it],
                    data["host_index"][it],
                    data["y"][it] - pi_g_in,
                    data["X_pair"][iv],
                    iv_hsim_all,
                )
                rf_oof_5[si, sl] = np.mean(ml, axis=1)
                rf_tsd_oof_5[si, sl] = np.std(ml, axis=1, ddof=1)
                inner_trees[si].append((ml, dl, slf))
                if si == 0:
                    r_it = y_deconf_it - est_g.oob_prediction_
                    est_r = RandomForestRegressor(random_state=0, n_jobs=cpu_workers, **fast_rf).fit(
                        data["X_pair"][it], r_it
                    )
                    rml, _, rslf = extract_forest_leaf_tensors(
                        est_r,
                        data["X_pair"][it],
                        data["host_index"][it],
                        r_it,
                        data["X_pair"][iv],
                        iv_hsim_all,
                    )
                    records_s0.append(
                        {
                            "y_val": data["y"][iv],
                            "h_val": data["host_index"][iv],
                            "sh_max": sh_max_iv,
                            "mu_leaf": ml,
                            "delta_leaf": dl,
                            "s_leaf": slf,
                            "pi_g_val": pi_g_iv,
                            "alpha_sim_val": alpha_sim_iv,
                            "res_mu_leaf": rml,
                            "res_s_leaf": rslf,
                        }
                    )
                    z_chunks.append(
                        compute_similarity_features_from_matrices(
                            iv_hsim_it, iv_gsim_it, np.mean(slf, axis=1)
                        )
                    )

        z_oof = np.vstack(z_chunks)
        lda_p, res_p = tune_leaf_dealiased_params(records_s0)

        lda_oof_5 = np.zeros_like(rf_oof_5)
        lda_tsd_oof_5 = np.zeros_like(rf_oof_5)
        for si in range(len(SEEDS)):
            off_l = 0
            for ml, dl, slf in inner_trees[si]:
                nv = ml.shape[0]
                wl = np.power(np.clip(slf / lda_p[0], 0.0, 1.0), lda_p[1])
                lt = ml - (1.0 - wl) * dl
                lda_oof_5[si, off_l : off_l + nv] = np.mean(lt, axis=1)
                lda_tsd_oof_5[si, off_l : off_l + nv] = np.std(lt, axis=1, ddof=1)
                off_l += nv

        pmap: dict[str, np.ndarray] = {
            mn: ext_base_preds[f"{reg_lbl}__{mn}"]
            for mn in ["PAIR_RF", "AttentiveFP", "GINE", *NULLS_EXTERNAL]
        }
        for mn in new_models:
            pmap[mn] = np.zeros((len(SEEDS), len(ext)), dtype=np.float64)
        pmap["Naive_50_50"] = 0.5 * pmap["PAIR_RF"] + 0.5 * pmap["AttentiveFP"]

        ext_gsim_tr = ext_bundle["ext_g_sim_u"][:, np.unique(data["guest_index"][tr_idx])]
        ext_similarity_by_regime[reg_lbl] = np.max(0.5 * (
            ext_bundle["ext_h_sim_u"][:, data["host_index"][tr_idx]]
            + ext_bundle["ext_g_sim_u"][:, data["guest_index"][tr_idx]]
        ), axis=1)
        ext_tree_sd = {
            "PAIR_RF": np.zeros((len(SEEDS), len(ext)), dtype=np.float64),
            "LeafDeAliased_RF": np.zeros((len(SEEDS), len(ext)), dtype=np.float64),
        }
        gate_al_5 = np.zeros((len(SEEDS), len(ext)), dtype=np.float64)
        dgate_al_5 = np.zeros((len(SEEDS), len(ext)), dtype=np.float64)
        gate_oof_5 = np.zeros_like(rf_oof_5)
        dgate_oof_5 = np.zeros_like(rf_oof_5)
        conv_oof_5 = np.zeros_like(rf_oof_5)
        z_ext_list = []

        y_in = data["y"][val_idx_all]
        h_in = data["host_index"][val_idx_all]

        for si, s in enumerate(SEEDS):
            out_e = fit_dealiased_outer_seed(
                data["X_pair"][tr_idx],
                data["X_guest"][tr_idx],
                data["y"][tr_idx],
                data["host_index"][tr_idx],
                ext_bundle["X_pair_ext"],
                ext_bundle["X_guest_ext"],
                ext_bundle["ext_h_sim_u"],
                ext_gsim_tr,
                rf_c,
                grf_c,
                lda_p,
                res_p,
                s,
                rf_workers=cpu_workers,
            )
            if not np.allclose(out_e["PAIR_RF"], pmap["PAIR_RF"][si], rtol=0, atol=1e-9):
                raise RuntimeError(f"External PAIR_RF row/seed parity failed on {reg_lbl}, seed {s}")
            pmap["LeafDeAliased_RF"][si] = out_e["LeafDeAliased_RF"]
            pmap["DeAliased_Residual_RF"][si] = out_e["DeAliased_Residual_RF"]
            ext_tree_sd["PAIR_RF"][si] = out_e["PAIR_RF_tree_sd"]
            ext_tree_sd["LeafDeAliased_RF"][si] = out_e["LeafDeAliased_RF_tree_sd"]
            z_ext_list.append(out_e["z_features"])

            ac = fit_convex_stack_weight(y_in, rf_oof_5[si], afp_in[si])
            pmap["Convex_Inner_Stack"][si] = (
                ac * pmap["PAIR_RF"][si] + (1.0 - ac) * pmap["AttentiveFP"][si]
            )
            conv_oof_5[si] = convex_oof_predictions(y_in, rf_oof_5[si], afp_in[si], fold_ids_all)

            wg, bg, zcg = fit_inductive_ood_gate(
                z_oof, y_in, rf_oof_5[si], afp_in[si], fold_ids_all, h_in
            )
            pg_e, al_e = apply_inductive_ood_gate(
                out_e["z_features"], pmap["PAIR_RF"][si], pmap["AttentiveFP"][si], wg, bg, zcg
            )
            pmap["Inductive_OOD_Gate"][si] = pg_e
            gate_al_5[si] = al_e
            for fk in np.unique(fold_ids_all):
                m_va = fold_ids_all == fk
                m_tr = ~m_va
                wkg, bkg, zckg = fit_inductive_ood_gate(
                    z_oof[m_tr],
                    y_in[m_tr],
                    rf_oof_5[si, m_tr],
                    afp_in[si, m_tr],
                    fold_ids_all[m_tr],
                    h_in[m_tr],
                )
                gate_oof_5[si, m_va], _ = apply_inductive_ood_gate(
                    z_oof[m_va], rf_oof_5[si, m_va], afp_in[si, m_va], wkg, bkg, zckg
                )

            wdg, bdg, zcdg = fit_inductive_ood_gate(
                z_oof, y_in, lda_oof_5[si], afp_in[si], fold_ids_all, h_in
            )
            pdg_e, dal_e = apply_inductive_ood_gate(
                out_e["z_features"],
                pmap["LeafDeAliased_RF"][si],
                pmap["AttentiveFP"][si],
                wdg,
                bdg,
                zcdg,
            )
            pmap["Inductive_DeAliased_Gate"][si] = pdg_e
            dgate_al_5[si] = dal_e
            for fk in np.unique(fold_ids_all):
                m_va = fold_ids_all == fk
                m_tr = ~m_va
                wkdg, bkdg, zckdg = fit_inductive_ood_gate(
                    z_oof[m_tr],
                    y_in[m_tr],
                    lda_oof_5[si, m_tr],
                    afp_in[si, m_tr],
                    fold_ids_all[m_tr],
                    h_in[m_tr],
                )
                dgate_oof_5[si, m_va], _ = apply_inductive_ood_gate(
                    z_oof[m_va],
                    lda_oof_5[si, m_va],
                    afp_in[si, m_va],
                    wkdg,
                    bkdg,
                    zckdg,
                )

        ext_preds_by_regime[reg_lbl] = pmap
        ext_gate_alpha_by_regime[reg_lbl] = {
            "Inductive_OOD_Gate": gate_al_5,
            "Inductive_DeAliased_Gate": dgate_al_5,
        }

        z_ext_mean = np.mean(np.stack(z_ext_list, axis=0), axis=0)
        d_h_in, d_g_in = 1.0 - z_oof[:, 0], 1.0 - z_oof[:, 2]
        d_h_ex, d_g_ex = 1.0 - z_ext_mean[:, 0], 1.0 - z_ext_mean[:, 2]

        ext_cm_defs = {
            "PAIR_RF": (
                rf_oof_5,
                pmap["PAIR_RF"],
                np.mean(rf_tsd_oof_5, axis=0),
                np.mean(ext_tree_sd["PAIR_RF"], axis=0),
            ),
            "LeafDeAliased_RF": (
                lda_oof_5,
                pmap["LeafDeAliased_RF"],
                np.mean(lda_tsd_oof_5, axis=0),
                np.mean(ext_tree_sd["LeafDeAliased_RF"], axis=0),
            ),
            "AttentiveFP": (
                afp_in,
                pmap["AttentiveFP"],
                np.std(afp_in, axis=0, ddof=1),
                np.std(pmap["AttentiveFP"], axis=0, ddof=1),
            ),
            "Inductive_OOD_Gate": (
                gate_oof_5,
                pmap["Inductive_OOD_Gate"],
                np.std(gate_oof_5, axis=0, ddof=1),
                np.std(pmap["Inductive_OOD_Gate"], axis=0, ddof=1),
            ),
            "Inductive_DeAliased_Gate": (
                dgate_oof_5,
                pmap["Inductive_DeAliased_Gate"],
                np.std(dgate_oof_5, axis=0, ddof=1),
                np.std(pmap["Inductive_DeAliased_Gate"], axis=0, ddof=1),
            ),
        }
        for model, oof in [("Naive_50_50", 0.5 * rf_oof_5 + 0.5 * afp_in), ("Convex_Inner_Stack", conv_oof_5)]:
            ext_cm_defs[model] = (
                oof, pmap[model], np.std(oof, axis=0, ddof=1), np.std(pmap[model], axis=0, ddof=1),
            )
        chw_reg: dict[tuple[str, float, str], np.ndarray] = {}
        for cm_name, (oof_5, ex_5, sd_in, sd_ex) in ext_cm_defs.items():
            abs_r = np.abs(y_in - np.mean(oof_5, axis=0))
            sd_seed_ex = np.std(ex_5, axis=0, ddof=1)
            U_in = np.column_stack([d_h_in, d_g_in, sd_in])
            U_ex = np.column_stack([d_h_ex, d_g_ex, sd_ex])
            for alpha_miscov in [0.10, 0.20]:
                hw_m = compute_conformal_halfwidths(
                    abs_r, U_in, fold_ids_all, U_ex, sd_seed_ex, alpha_miscov
                )
                for um, arr in hw_m.items():
                    chw_reg[(cm_name, alpha_miscov, um)] = arr
        ext_conformal_by_regime[reg_lbl] = chw_reg
        print(f"  External CPU fits complete for {reg_lbl} ({time.perf_counter()-t0:.1f}s)", flush=True)

    itc_mask = ext["assay_technique"].values == "ITC"
    lp_pair = ext["strictly_pair_disjoint_leakproof"].astype(bool).values
    lp_gp = ext["strictly_guest_and_pair_disjoint_leakproof"].astype(bool).values
    lp_host = ext["strictly_host_disjoint_leakproof"].astype(bool).values

    ext_cohorts = [
        ("full_suprabench_2383", "ext_itc_pair_disjoint_all_81", itc_mask & lp_pair, True),
        ("full_suprabench_2383", "ext_itc_guest_and_pair_disjoint_44", itc_mask & lp_gp, True),
        (
            "full_suprabench_2383",
            "ext_itc_SAMPL7_9_unseen_modified_CDs_21",
            itc_mask & lp_host & (ext["host_family"].values == "cyclodextrin"),
            True,
        ),
        (
            "full_suprabench_2383",
            "ext_itc_SAMPL7_TrimerTrip_clip_16",
            itc_mask & (ext["host_code"].values == "clip"),
            True,
        ),
        (
            "suprabench_no_cyclodextrin_2031",
            "ext_ood_cyclodextrin_all_itc_71",
            itc_mask & (ext["host_family"].values == "cyclodextrin"),
            True,
        ),
        (
            "suprabench_no_cucurbituril_1650",
            "ext_ood_cucurbituril_all_itc_48",
            itc_mask & (ext["host_family"].values == "cucurbituril"),
            True,
        ),
        ("full_suprabench_2383", "ext_itc_host_disjoint_all_37", itc_mask & lp_host, False),
        ("full_suprabench_2383", "ext_itc_all_178", itc_mask, False),
    ]

    ext_models_eval = [
        *POINT_MODELS,
        "GINE",
        "DeAliased_Residual_RF",
        "Inductive_DeAliased_Gate",
        *NULLS_EXTERNAL,
    ]

    ext_summary_rows = []
    for reg_lbl, coh_name, cmask, is_prim6 in ext_cohorts:
        idx = np.where(cmask)[0]
        yt = y_ext[idx]
        pmap = ext_preds_by_regime[reg_lbl]
        null_r2_s = np.array(
            [max(std_r2(yt, pmap[nm][si, idx]) for nm in NULLS_EXTERNAL) for si in range(len(SEEDS))]
        )
        bn_name = max(
            NULLS_EXTERNAL,
            key=lambda nm: float(np.mean([std_r2(yt, pmap[nm][si, idx]) for si in range(len(SEEDS))])),
        )
        for mname in ext_models_eval:
            parr = pmap[mname]
            r2s = [std_r2(yt, parr[si, idx]) for si in range(len(SEEDS))]
            maes = [float(mean_absolute_error(yt, parr[si, idx])) for si in range(len(SEEDS))]
            rhos = [safe_spearman(yt, parr[si, idx]) for si in range(len(SEEDS))]
            offs = [float(np.mean(yt - parr[si, idx])) for si in range(len(SEEDS))]
            dms = [r2s[si] - null_r2_s[si] for si in range(len(SEEDS))]
            al_m = (
                float(np.mean(ext_gate_alpha_by_regime[reg_lbl][mname][:, idx]))
                if mname in ext_gate_alpha_by_regime[reg_lbl]
                else np.nan
            )
            ext_summary_rows.append(
                {
                    "train_regime": reg_lbl,
                    "external_cohort": coh_name,
                    "is_primary_6_cohort": is_prim6,
                    "n_complexes": int(len(idx)),
                    "model": mname,
                    "r2_mean": float(np.mean(r2s)),
                    "r2_sd": float(np.std(r2s, ddof=1)),
                    "r2_min": float(np.min(r2s)),
                    "r2_max": float(np.max(r2s)),
                    "mae_mean": float(np.mean(maes)),
                    "spearman_mean": float(np.nanmean(rhos)),
                    "signed_offset_mean": float(np.mean(offs)),
                    "margin_vs_best_null_mean": float(np.mean(dms)),
                    "best_null_name": bn_name,
                    "best_null_r2_mean": float(np.mean(null_r2_s)),
                    "mean_gate_alpha": al_m,
                }
            )
    df_ext_summary = pd.DataFrame(ext_summary_rows)
    atomic_write_csv(df_ext_summary, out_dir / "blending_gating_external_summary.csv")

    fewshot_rows: list[dict[str, Any]] = []
    conformal_rows: list[dict[str, Any]] = []
    for regime in ["host_cold", "guest_cold", "double_cold", "row_random"]:
        group = [fold_results_map[sp["fold_id"]] for sp in splits if sp["regime"] == regime]
        y_eval = np.concatenate([data["y"][fr["te"]] for fr in group])
        sim_eval = np.concatenate([
            sim_lookup.loc[[(fr["fold_id"], int(i)) for i in fr["te"]]].to_numpy() for fr in group
        ])
        for model in CONFORMAL_MODELS:
            preds = np.concatenate([np.mean(fr["outer_preds"][model], axis=0) for fr in group])
            widths = {
                (a, method): np.concatenate([fr["conformal_hw"][(model, a, method)] for fr in group])
                for a in (0.10, 0.20) for method in UNCERTAINTY_METHODS
            }
            append_interval_rows(conformal_rows, "canonical", regime, model, y_eval, preds, sim_eval, widths)

    cg_to_gidx: dict[str, int] = {}
    for guest, gi in zip(data["cg"], data["guest_index"]):
        cg_to_gidx.setdefault(guest, int(gi))
    for fi, family in enumerate(ALL_FAMILIES):
        fid = f"family_cold/{family}"
        result = fold_results_map[fid]
        test = result["te"]
        y_eval = data["y"][test]
        similarity = sim_lookup.loc[[(fid, int(i)) for i in test]].to_numpy()
        cohort = FAMILY_DISPLAY[family]
        for model in CONFORMAL_MODELS:
            append_interval_rows(
                conformal_rows, "family_cold", cohort, model, y_eval,
                np.mean(result["outer_preds"][model], axis=0), similarity,
                {(a, method): hw for (m, a, method), hw in result["conformal_hw"].items() if m == model},
            )
        evaluate_fewshot_cohort(
            fewshot_rows, conformal_rows, "family_cold", cohort, y_eval, data["cg"][test],
            cg_to_gidx, data["GuestSim"], similarity, result["outer_preds"], result["conformal_hw"],
            seed_base=20261206 + 10000 * fi, seed_step=100, include_random=family == "cyclodextrin",
        )

    for ci, (reg_lbl, cohort, mask, primary) in enumerate(ext_cohorts):
        idx = np.flatnonzero(mask)
        y_eval = y_ext[idx]
        similarity = ext_similarity_by_regime[reg_lbl][idx]
        pmap = {m: ext_preds_by_regime[reg_lbl][m][:, idx] for m in CONFORMAL_MODELS}
        cohort_widths = {key: hw[idx] for key, hw in ext_conformal_by_regime[reg_lbl].items()}
        for model in CONFORMAL_MODELS:
            append_interval_rows(
                conformal_rows, "external_itc", cohort, model, y_eval,
                np.mean(pmap[model], axis=0), similarity,
                {(a, method): hw for (m, a, method), hw in cohort_widths.items() if m == model},
            )
        if not primary:
            continue
        groups = ext["stereo_agnostic_op_guest_smiles"].to_numpy()[idx]
        guest_rep: dict[str, int] = {}
        for guest, i in zip(groups, idx):
            guest_rep.setdefault(guest, int(i))
        is_cd_ood = cohort == "ext_ood_cyclodextrin_all_itc_71"
        evaluate_fewshot_cohort(
            fewshot_rows, conformal_rows, "external_itc", cohort, y_eval, groups, guest_rep,
            ext_bundle["ext_g_self_sim"], similarity, pmap, cohort_widths,
            seed_base=20261206 if is_cd_ood else 20271206 + 10000 * ci,
            seed_step=1000, include_random=is_cd_ood,
        )

    df_fewshot = pd.DataFrame(fewshot_rows)
    atomic_write_csv(df_fewshot, out_dir / "fewshot_maximin_summary.csv")

    df_conformal = pd.DataFrame(conformal_rows)
    atomic_write_csv(df_conformal, out_dir / "conformal_coverage_summary.csv")
    historic = pd.read_csv(rev_root / "results/core_benchmark/results/external_zeroshot_benchmark.csv")
    historic_r2 = historic.loc[
        (historic["external_cohort"] == "ext_itc_pair_disjoint_all_81") & (historic["model"] == "PAIR_RF"), "r2_mean",
    ].iloc[0]
    write_conformal_report(
        out_dir, df_internal_summary, df_ext_summary, df_fewshot, df_conformal, external_overlap, len(splits),
        max(fr["max_frozen_rf_diff"] for fr in fold_results_map.values()), historic_r2,
    )
    print(
        f"[Stage 3] Saved all CSV & Parquet artifacts in {time.perf_counter()-t0:.1f}s.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["all", "gpu_inner", "gpu_external", "cpu_eval"],
        default="all",
    )
    parser.add_argument("--upstream-scrub-dir", type=Path, default=DEFAULT_SCRUB_ROOT)
    parser.add_argument("--revision-dir", type=Path, default=DEFAULT_REV_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gpu-workers", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=16)
    args = parser.parse_args()

    scrub_root = args.upstream_scrub_dir.resolve()
    rev_root = args.revision_dir.resolve()
    out_dir = args.out_dir.resolve()
    cache_dir = out_dir / "conformal_stage_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    data = load_internal_dataset(scrub_root)
    splits = build_outer_splits(data, scrub_root)
    hpo_df = pd.read_csv(rev_root / "results/core_benchmark/results/hpo_selected_configs.csv")
    ext_csv = rev_root / "results/core_benchmark/external_itc/external_itc_harmonized.csv"

    if args.stage in ("all", "gpu_inner"):
        run_stage_gpu_inner(data, splits, hpo_df, scrub_root, cache_dir, args.gpu_workers, args.cpu_workers)

    if args.stage in ("all", "gpu_external", "cpu_eval"):
        ext_bundle = build_external_bundle(data, ext_csv)
    else:
        ext_bundle = {}

    if args.stage in ("all", "gpu_external"):
        ext_base = run_stage_gpu_external(data, ext_bundle, hpo_df, cache_dir, rev_root, args.cpu_workers)
    elif args.stage == "cpu_eval":
        with np.load(cache_dir / "external_base_preds.npz") as loaded:
            ext_base = {k: loaded[k] for k in loaded.files}
    else:
        ext_base = {}

    if args.stage in ("all", "cpu_eval"):
        run_stage_cpu_eval(
            data,
            splits,
            ext_bundle,
            ext_base,
            hpo_df,
            rev_root,
            cache_dir,
            out_dir,
            args.cpu_workers,
            scrub_root,
        )


if __name__ == "__main__":
    main()
