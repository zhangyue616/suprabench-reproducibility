#!/usr/bin/env python3
"""Standalone cold-start reproducibility and split-disjointness verifier for suprabench-reproducibility v2.0.0."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KCAL_PER_LOG10 = 1.364247


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def std_r2(y: np.ndarray, yp: np.ndarray) -> float:
    denom = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yp) ** 2)) / denom


def parse_strict_bool(series: pd.Series) -> pd.Series:
    mapped = series.map({True: True, False: False, "True": True, "False": False, 1: True, 0: False})
    assert mapped.notna().all(), "Unexpected boolean token in series"
    return mapped.astype(bool)


def main() -> None:
    root = Path(__file__).resolve().parent
    manifest_path = root / "PUBLIC_REPO_V2_MANIFEST.json"
    assert manifest_path.is_file(), "Missing PUBLIC_REPO_V2_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. File-level SHA-256 digests, ASCII path hygiene, and zero nested archives
    checked = 0
    for entry in manifest["files"]:
        rel = entry["path"]
        assert rel.isascii(), f"Non-ASCII path in repo: {rel}"
        assert "file_role" in entry and "spdx_license" in entry, f"Incomplete manifest schema on {rel}"
        p = root / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty file: {rel}"
        assert p.suffix.lower() not in {".zip", ".lock", ".pyc", ".pyo"}, f"Forbidden artifact type: {rel}"
        obs_sha = sha256_file(p)
        assert obs_sha == entry["sha256"], f"SHA-256 mismatch on {rel}: {obs_sha} != {entry['sha256']}"
        checked += 1

    # 2. Primary dataset, external ITC cohorts, and 36-record thermodynamic scale proof
    clean_df = pd.read_csv(root / "data/clean/suprabench_bap_clean_cond.csv")
    assert len(clean_df) == 2383, f"Expected 2,383 clean rows, got {len(clean_df)}"

    rk = pd.read_csv(root / "data/canonical_cpu/folds/canonical_row_keys.csv").sort_values("row_index")
    assert len(rk) == 2383
    assert rk["canonical_host_sha256"].nunique() == 188, "Expected 188 unique canonical hosts"
    assert rk["canonical_guest_sha256"].nunique() == 1152, "Expected 1,152 unique canonical guests"
    ch = rk["canonical_host_sha256"].to_numpy()
    cg = rk["canonical_guest_sha256"].to_numpy()

    ext_df = pd.read_csv(root / "data/external_itc/external_itc_harmonized.csv")
    is_repack = parse_strict_bool(ext_df["is_repackaged_sampl6_9"])
    strict_itc_df = ext_df[(~is_repack) & (ext_df["assay_technique"] == "ITC")].copy()
    assert len(strict_itc_df) == 178, f"Expected 178 strict external ITC rows, got {len(strict_itc_df)}"
    pair_disjoint = parse_strict_bool(strict_itc_df["strictly_pair_disjoint_leakproof"])
    guest_pair_disjoint = parse_strict_bool(strict_itc_df["strictly_guest_and_pair_disjoint_leakproof"])
    host_disjoint = parse_strict_bool(strict_itc_df["strictly_host_disjoint_leakproof"])
    assert int(pair_disjoint.sum()) == 81, "Expected 81 pair-disjoint external ITC rows"
    assert int(guest_pair_disjoint.sum()) == 44, "Expected 44 guest-and-pair-disjoint external ITC rows"
    assert int(host_disjoint.sum()) == 37, "Expected 37 host-disjoint external ITC rows"

    scale_df = pd.read_csv(root / "results/core_benchmark/thermodynamic_scale_proof.csv")
    sc36 = scale_df[
        (scale_df["subset"] == "exact_op_parent_itc") & (scale_df["candidate_scale"] == "log10_Ka_M_inv")
    ].iloc[0]
    assert int(sc36["n_records"]) == 36
    assert abs(float(sc36["identity_r2"]) - 0.99992) < 1e-4
    assert abs(float(sc36["pearson_r"]) - 0.99996) < 1e-4

    # 3. Direct set-intersection disjointness recomputed across all 30 cold outer folds & 120 cold inner folds
    f_host = pd.read_csv(root / "data/canonical_cpu/folds/folds_host_canonical.csv")
    f_guest = pd.read_csv(root / "data/canonical_cpu/folds/folds_guest_canonical.csv")
    f_double = pd.read_csv(root / "data/canonical_cpu/folds/folds_double_canonical.csv")
    f_fam = pd.read_csv(root / "data/canonical_cpu/folds/folds_family_canonical.csv")
    f_rand = pd.read_csv(root / "data/folds/folds_random.csv")

    assert int((f_host["role"] == "test").sum()) == 2383
    for _, g in f_host.groupby("fold_index"):
        tr_i = g[g["role"] == "train"]["row_index"].to_numpy()
        te_i = g[g["role"] == "test"]["row_index"].to_numpy()
        assert len(set(tr_i) & set(te_i)) == 0 and len(set(ch[tr_i]) & set(ch[te_i])) == 0

    assert int((f_guest["role"] == "test").sum()) == 2383
    for _, g in f_guest.groupby("fold_index"):
        tr_i = g[g["role"] == "train"]["row_index"].to_numpy()
        te_i = g[g["role"] == "test"]["row_index"].to_numpy()
        assert len(set(tr_i) & set(te_i)) == 0 and len(set(cg[tr_i]) & set(cg[te_i])) == 0

    assert int((f_double["role"] == "test").sum()) == 1716
    assert int((f_double["role"] == "train").sum()) == 16072
    for _, g in f_double.groupby("fold_index"):
        tr_i = g[g["role"] == "train"]["row_index"].to_numpy()
        te_i = g[g["role"] == "test"]["row_index"].to_numpy()
        assert len(set(tr_i) & set(te_i)) == 0
        assert len(set(ch[tr_i]) & set(ch[te_i])) == 0
        assert len(set(cg[tr_i]) & set(cg[te_i])) == 0

    expected_fam_counts = {
        "cyclodextrin": 352, "cucurbituril": 733, "calixarene": 536, "other": 581,
        "cavitand": 79, "pillararene": 57, "cyclophane": 28, "crown_ether": 17,
    }
    assert int((f_fam["role"] == "test").sum()) == 2383
    for fam_name, g in f_fam.groupby("held_family"):
        tr_i = g[g["role"] == "train"]["row_index"].to_numpy()
        te_i = g[g["role"] == "test"]["row_index"].to_numpy()
        assert len(te_i) == expected_fam_counts[str(fam_name)]
        assert len(set(ch[tr_i]) & set(ch[te_i])) == 0

    assert len(f_rand) == 2383 and f_rand["fold"].nunique() == 5

    inner_df = pd.read_csv(root / "data/canonical_cpu/folds/inner_folds_140.csv")
    inner_groups = list(inner_df.groupby(["outer_fold_id", "regime", "inner_k"], sort=False))
    assert len(inner_groups) == 140, f"Expected 140 inner folds, got {len(inner_groups)}"
    cold_inner_verified = 0
    for (fid, reg, ik), g in inner_groups:
        fit_i = g[g["role"] == "fit"]["row_index"].to_numpy()
        val_i = g[g["role"] == "val"]["row_index"].to_numpy()
        assert len(set(fit_i) & set(val_i)) == 0, f"Inner fit/val row overlap on {fid} k={ik}"
        if reg != "row_random":
            cold_inner_verified += 1
            if reg in ("host_cold", "family_cold", "double_cold"):
                assert len(set(ch[fit_i]) & set(ch[val_i])) == 0, f"Inner host overlap on {fid} k={ik}"
            if reg in ("guest_cold", "double_cold"):
                assert len(set(cg[fit_i]) & set(cg[val_i])) == 0, f"Inner guest overlap on {fid} k={ik}"
    assert cold_inner_verified == 120, f"Expected 120 cold inner folds, got {cold_inner_verified}"

    # 4. Direct per-record rescoring of headline R2, cross-family bias, leaf routing, and conformal PICP
    pcan = pd.read_parquet(root / "results/core_benchmark/predictions_revised_canonical.parquet")
    dc_rf = pcan[(pcan["regime"] == "double_cold") & (pcan["model"] == "PAIR_RF")]
    rf_r2_pooled = float(np.mean([std_r2(g["y_true"].to_numpy(), g["y_pred"].to_numpy()) for _, g in dc_rf.groupby("seed")]))
    rf_r2_eq = float(np.mean([
        np.mean([std_r2(gb["y_true"].to_numpy(), gb["y_pred"].to_numpy()) for _, gb in gs.groupby("fold_id")])
        for _, gs in dc_rf.groupby("seed")
    ]))
    assert abs(rf_r2_pooled - 0.3779) < 0.001, f"Unexpected PAIR_RF pooled R2: {rf_r2_pooled}"
    assert abs(rf_r2_eq - 0.3315) < 0.001, f"Unexpected PAIR_RF equal-block R2: {rf_r2_eq}"

    pfam = pd.read_parquet(root / "results/core_benchmark/predictions_revised_family.parquet")
    cd_rf = pfam[(pfam["fold_id"] == "family_cold/cyclodextrin") & (pfam["model"] == "PAIR_RF")]
    cd_afp = pfam[(pfam["fold_id"] == "family_cold/cyclodextrin") & (pfam["model"] == "AttentiveFP")]
    cd_rf_bias_kcal = -KCAL_PER_LOG10 * float(np.mean([(g["y_pred"] - g["y_true"]).mean() for _, g in cd_rf.groupby("seed")]))
    cd_afp_bias_kcal = -KCAL_PER_LOG10 * float(np.mean([(g["y_pred"] - g["y_true"]).mean() for _, g in cd_afp.groupby("seed")]))
    assert abs(cd_rf_bias_kcal - (-3.357)) < 0.01, f"Unexpected CD PAIR_RF bias: {cd_rf_bias_kcal}"
    assert abs(cd_afp_bias_kcal - (-0.288)) < 0.01, f"Unexpected CD AttentiveFP bias: {cd_afp_bias_kcal}"

    p3c = pd.read_parquet(root / "results/conformal_and_calibration/conformal_canonical_preds.parquet")
    dc_blend = p3c[(p3c["regime"] == "double_cold") & (p3c["model"] == "Naive_50_50")]
    blend_r2_pooled = float(np.mean([std_r2(g["y_true"].to_numpy(), g["y_pred"].to_numpy()) for _, g in dc_blend.groupby("seed")]))
    blend_r2_eq = float(np.mean([
        np.mean([std_r2(gb["y_true"].to_numpy(), gb["y_pred"].to_numpy()) for _, gb in gs.groupby("fold_id")])
        for _, gs in dc_blend.groupby("seed")
    ]))
    assert abs(blend_r2_pooled - 0.3903) < 0.0015, f"Unexpected Naive_50_50 pooled R2: {blend_r2_pooled}"
    assert abs(blend_r2_eq - 0.3418) < 0.0015, f"Unexpected Naive_50_50 equal-block R2: {blend_r2_eq}"

    dc_blend_ens = dc_blend.groupby(["fold_id", "row_index"], as_index=False).agg(
        y_true=("y_true", "first"),
        y_pred=("y_pred", "mean"),
        hw_sd=("hw90_naive_5seed_sd", "first"),
        hw_homo=("hw90_unweighted_conformal", "first"),
        hw_loc=("hw90_sim_weighted_conformal", "first"),
    )
    abs_err = np.abs(dc_blend_ens["y_true"].to_numpy() - dc_blend_ens["y_pred"].to_numpy())
    picp_sd = float(np.mean(abs_err <= dc_blend_ens["hw_sd"].to_numpy()))
    picp_homo = float(np.mean(abs_err <= dc_blend_ens["hw_homo"].to_numpy()))
    picp_loc = float(np.mean(abs_err <= dc_blend_ens["hw_loc"].to_numpy()))
    assert abs(picp_sd - 0.1142) < 0.003, f"Unexpected double-cold Gaussian PICP: {picp_sd}"
    assert abs(picp_homo - 0.8800) < 0.003, f"Unexpected double-cold homoscedastic PICP: {picp_homo}"
    assert abs(picp_loc - 0.8759) < 0.003, f"Unexpected double-cold local PICP: {picp_loc}"

    # 5. Summary ledgers, donor routing, calibration bounds, and +1000.0 outer-test perturbation receipts
    fm_int = pd.read_csv(root / "results/foundation_models/fm_internal_summary.csv")
    fm_leak = json.loads((root / "results/foundation_models/fm_leakage_audit.json").read_text(encoding="utf-8"))
    assert len(fm_int) > 0 and fm_leak["status"] == "PASS"
    assert all(float(v) == 0.0 for k, v in fm_leak["checks"].items() if k.endswith("max_abs_diff"))

    mac_df = pd.read_csv(root / "results/complementarity_3d/comp3d_macrocycle_fidelity.csv")
    assert len(mac_df) >= 6

    conf_sum = pd.read_csv(root / "results/conformal_and_calibration/conformal_coverage_summary.csv")
    fs_sum = pd.read_csv(root / "results/conformal_and_calibration/fewshot_maximin_summary.csv")
    assert len(conf_sum) == 5544, f"Expected 5,544 conformal summary rows, got {len(conf_sum)}"
    ext_cd_k10 = float(fs_sum[
        (fs_sum["cohort"] == "ext_ood_cyclodextrin_all_itc_71")
        & (fs_sum["k_labels"] == 10)
        & (fs_sum["design"] == "fp_maximin")
        & (fs_sum["estimator"] == "ridge_slope1")
        & (fs_sum["model"] == "Naive_50_50")
    ]["r2_median_5seed_mean"].iloc[0])
    assert abs(ext_cd_k10 - 0.3936) < 0.002

    shap_df = pd.read_csv(root / "results/supramolecular_chemistry/c1_treeshap_kcal_by_family.csv")
    cb_leaf_rows = shap_df[
        (shap_df["record_type"] == "in_bag_donor")
        & (shap_df["scope"] == "internal_family_cold")
        & (shap_df["family"] == "cyclodextrin")
        & (shap_df["term"] == "cucurbituril")
        & (shap_df["seed"].astype(str).isin(["0", "1", "2", "3", "4"]))
    ]
    assert len(cb_leaf_rows) == 5 and abs(float(cb_leaf_rows["leaf_weight_fraction"].astype(float).mean()) - 0.5944) < 0.001

    kit_df = pd.read_csv(root / "results/supramolecular_chemistry/c4_catalog_10reagent_panel.csv")
    assert not any(c.lower().startswith("rebek_") for c in kit_df.columns) and "guest_to_ringband_cyl_vol_ratio_betaCD" in kit_df.columns
    kit_k10 = kit_df[(kit_df["record_type"] == "calibration_curve") & (pd.to_numeric(kit_df["k_labels"], errors="coerce") == 10)].iloc[0]
    assert int(float(kit_k10["n_eval"])) == 55 and abs(float(kit_k10["r2"]) - (-0.7937)) < 0.002

    chem_leak = json.loads((root / "results/supramolecular_chemistry/chemistry_leakage_audit.json").read_text(encoding="utf-8"))
    assert chem_leak["status"] == "PASS" and float(chem_leak["max_abs_diff"]) == 0.0

    runs_dir = root / "runs"
    runs_dir.mkdir(exist_ok=True)
    receipt = {
        "status": "PASS",
        "utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": ".",
        "verified_manifest_files": checked,
        "suprabench_clean_rows": len(clean_df),
        "external_strict_itc_rows": len(strict_itc_df),
        "external_pair_disjoint_itc_rows": int(pair_disjoint.sum()),
        "cold_outer_folds_recomputed_zero_overlap": 30,
        "cold_inner_folds_recomputed_zero_overlap": cold_inner_verified,
        "double_cold_pair_rf_r2_pooled": round(rf_r2_pooled, 6),
        "double_cold_pair_rf_r2_equal_block": round(rf_r2_eq, 6),
        "double_cold_naive_50_50_r2_pooled": round(blend_r2_pooled, 6),
        "double_cold_naive_50_50_r2_equal_block": round(blend_r2_eq, 6),
        "double_cold_naive_50_50_picp90_homoscedastic": round(picp_homo, 6),
        "double_cold_naive_50_50_picp90_local": round(picp_loc, 6),
        "cyclodextrin_holdout_rf_bias_kcal_mol": round(cd_rf_bias_kcal, 4),
        "cyclodextrin_holdout_afp_bias_kcal_mol": round(cd_afp_bias_kcal, 4),
        "external_cd_k10_maximin_r2_median": round(ext_cd_k10, 4),
        "foundation_perturbation_audit": fm_leak["status"],
        "chemistry_perturbation_audit": chem_leak["status"],
    }
    (runs_dir / "COLD_START_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"[VERIFY v2.0.0 PASS] {checked} SHA-256 digests; 30 cold outer & {cold_inner_verified} cold inner folds "
        f"recomputed disjoint; per-record R2/bias/PICP & 2 perturbation receipts verified.",
        flush=True,
    )


if __name__ == "__main__":
    main()
