# Cold-Split Transfer Regimes, Cross-Family Tree Bias, and Few-Guest Calibration in Supramolecular Host-Guest Affinity Prediction (v2.0.0)

**Author:** Yue Zhang (`zy616@njust.edu.cn`)  
**Affiliation:** School of Computer Science and Engineering, Nanjing University of Science and Technology  
**Repository:** https://github.com/zhangyue616/suprabench-reproducibility (Release `v2.0.0`)

Curated supramolecular host-guest affinity tables, entity-disjoint canonical cold splits (`35` outer folds and `140` task-matched inner folds), harmonized OpenFF Taproom and SAMPL6-SAMPL9 isothermal titration calorimetry (ITC) benchmarks, per-record saved predictions, figure generators, and standalone reproducibility verifiers accompanying this *Journal of Chemical Information and Modeling* study.

## Quick Cold-Start Verification (Runs Standalone From a Clean Clone)

Install the lightweight verification dependencies and run the single-command verifier:

```bash
python -m pip install -r requirements-verify.txt
python verify_reproducibility_v2.py
```

`verify_reproducibility_v2.py` executes in `<15 s` on a single CPU with zero external caches and verifies:
1. Raw-byte SHA-256 checksums across every packaged file in `PUBLIC_REPO_V2_MANIFEST.json` (LF-normalized via `.gitattributes` `* -text` for cross-platform Windows/Linux/macOS git parity).
2. True set-intersection canonical-key (`SHA-256` RDKit isomeric SMILES) disjointness recomputed directly from `data/canonical_cpu/folds/` across all `30` cold outer folds (`5` host-cold, `5` guest-cold, `12` double-cold, `8` host-family holdouts; plus `5` row-random comparators = `35` outer splits) and all `120` cold inner folds (`140` total inner folds including `20` row-random inner folds).
3. Dataset and thermodynamic scale invariants: `2,383` curated SupraBench records (`2,260` unique canonical pairs, `188` canonical hosts, `1,152` canonical guests), `178` strict external ITC records (`81` chemically pair-disjoint, `44` guest-and-pair-disjoint, `37` host-disjoint, `97` chemically overlapping with SupraBench), and the `36`-record (`35`-pair) exact-match thermodynamic identity proof (`log10(Ka / M^-1)` at `1 M`, `R^2 = 0.99992`, `r = 0.99996`).
4. Direct per-record rescoring of headline results from packaged Parquet predictions: `Descriptor-RF` (`PAIR_RF`) double-cold `R^2 = 0.378` pooled / `0.331` equal-block; `Naive_50_50` blend double-cold `R^2 = 0.390` pooled / `0.342` equal-block and `90%`-nominal empirical coverage (`11.4%` five-seed Gaussian SD vs `88.0%` homoscedastic and `87.6%` locally scaled inner-fold intervals); cyclodextrin leave-family-out free-energy bias (`-3.36 kcal/mol` for `Descriptor-RF` with `59.4%` cucurbituril donor-leaf weight vs `-0.29 kcal/mol` for `AttentiveFP`); ten-guest Morgan Maximin external cyclodextrin ITC recalibration (`R^2 = +0.394`, `0.80 kcal/mol` MAE) vs the retrospective negative-control cage-free `10`-reagent catalog panel (`R^2 = -0.794`, `1.22 kcal/mol` MAE on `55` held-out rows); and both `+1000.0` outer-test label-perturbation receipts (`max_abs_diff = 0.0`).

## Repository Layout and Scientific Modules

- `data/clean/suprabench_bap_clean_cond.csv`: Curated `2,383`-record SupraBench corpus (`298.15 K` fixed conversion `DeltaG^o = -1.364247 * log10(Ka)`).
- `data/canonical_cpu/folds/`: Canonical entity-disjoint fold tables (`canonical_row_keys.csv`, `folds_host_canonical.csv`, `folds_guest_canonical.csv`, `folds_double_canonical.csv`, `folds_family_canonical.csv`, and `inner_folds_140.csv`). `data/folds/folds_double_cold_test.csv` (`1,984` raw-string appearances) is retained solely as the pre-canonicalization reference for Figure 2b.
- `data/external_itc/`: Harmonized OpenFF Taproom and SAMPL6-SAMPL9 benchmark (`178` strict ITC records within `208` deduplicated rows) and `EXTERNAL_LICENSE_MANIFEST.json`.
- `curation/`: Completed `47`-group operational-parent domain adjudication workbook (`44` valid protonation/salt merges, `3` upstream name-SMILES conflicts `G01-G03` kept separate), `189`-host family audit (`188` unique canonical hosts), `300 DPI` structure sheets, and `build_curation_package.py`.
- `results/core_benchmark/`: Core `35`-fold metrics, `140`-fold support summaries, `3,000`-draw Owen pigeonhole bootstrap intervals, `36`-record thermodynamic unit proof, `32D` TreeSHAP attributions, and per-record `predictions_revised_{canonical,family}.parquet`.
- `results/foundation_models/`: Pretrained `1D-SMILES` (`ChemBERTa-2` MLM/MTR frozen & top-2-layer fine-tuned, `MoLFormer-XL`) and `3D` (`Uni-Mol`) encoder evaluations, `0/189` host truncation audit, per-record parquets, and `fm_leakage_audit.json`.
- `results/complementarity_3d/`: Partner-separable single-conformer `3D` complementarity vs `63D` coordinate-free `2D` packing-electrostatic proxy (`2D_PackingElecProxy_RF`), single-conformer vacuum pore-collapse diagnostics (`comp3d_macrocycle_fidelity.csv`), and `mol3d_conformer_ledger.parquet`.
- `results/conformal_and_calibration/`: Equal `50/50` cross-architecture blend (`Naive_50_50`), similarity-routed OOD gating ablations, inner-fold conformal coverage (`5,544` rows), `1,500`-draw Morgan Maximin calibration summaries, and per-record `conformal_{canonical,family}_preds.parquet` (including `90%` and `80%` interval half-widths).
- `results/supramolecular_chemistry/`: Franks-Masson (2026) elemental-composition baselines (`c1_*`), family-resolved `kcal/mol` TreeSHAP and donor-leaf decompositions, `@/@@` stereoisomer and aqueous/medium strata (`c2_*`), `M <= 20` open-pore conformer ensembles (`149` retained conformers across six canonical macrocycles) and `178/178` deposited host SDF `3D` controls (`c3_*`), retrospective `1,500`-draw Maximin mechanism ledger (`c4_maximin_chemical_mechanism.csv`), retrospective cage-free `10`-reagent catalog negative control (`c4_catalog_10reagent_panel.csv`), applicability-domain bounds (`c4_applicability_domain_physics.csv`), and `chemistry_leakage_audit.json`.
- `figures/`: Publication `600 DPI` `.png` and vector `.pdf` assets (`TOC_Graphic`, `Figure_1` through `Figure_6`, `Figure_S1` through `Figure_S6`, and `RENDERING_RECEIPT.json`).

## Split Map, Naming Crosswalk, and Methodological Notes

- **35 Outer Splits & 140 Inner Folds:** `5` `row_random` (`fold_0..4`) + `5` `host_cold` (`fold_0..4`, `2,383` test) + `5` `guest_cold` (`fold_0..4`, `2,383` test) + `12` `double_cold` (`seed_0..11` denoting block `0..11`, `1,716` test and `16,072` train appearances; off-diagonal single-side pairs excluded) + `8` `family_cold` leave-one-family-out splits (`352` cyclodextrin, `733` cucurbituril, `536` calixarene, `581` miscellaneous `other`, `79` cavitand, `57` pillararene, `28` cyclophane, `17` crown ether = `2,383`). Every outer training split is partitioned into `K = 4` task-matched inner folds (`120` entity-disjoint cold inner folds + `20` row-random inner folds = `140`).
- **Model & Metric Crosswalk:**
  - `PAIR_RF` in CSV/Parquet tables corresponds to `Descriptor-RF` (`32D` physicochemical + topological pair forest) in the manuscript.
  - `Convex_Inner_Stack`, `LeafDeAliased_RF`, `DeAliased_Residual_RF`, and `Inductive_DeAliased_Gate` in `conformal_*` tables are exploratory inner-fold ablations retained for completeness alongside reported `Naive_50_50` and `Inductive_OOD_Gate`.
  - Summary CSVs report `log10 Ka` errors unless columns carry an explicit `_kcal_mol` suffix (`1 log10 Ka = 1.364247 kcal/mol` at `298.15 K`; signed free-energy bias `DeltaG^o_pred - DeltaG^o_obs = -1.364247 * (log10 Ka_pred - log10 Ka_obs)`).
  - External `n = 81` pair-disjoint `Descriptor-RF` comparators appear under three documented protocols: matched five-seed refit (`R^2 = 0.585`, Table 4), archived baseline ensemble (`R^2 = 0.596`, Table S4 / Table S13b), and foundation-stage shared-draw refit (`R^2 = 0.577`, Table S3). Similarly, `59.4%` (`c1_treeshap_kcal_by_family.csv`) is the five-seed cucurbituril donor-leaf weight on held-out cyclodextrins, whereas `55.9%` (`rf_leaf_provenance.csv`) is the seed-0 diagnostic snapshot.
  - Greedy Maximin draws (`1,500` paired draws per cohort and budget) select a uniform random first guest group and deterministically pick subsequent farthest Morgan Tanimoto groups (`0` label reads), withholding `100%` of selected-group rows from evaluation (grouped by canonical isomeric guest key on internal SupraBench cohorts and stereo-agnostic operational parent on external ITC cohorts).
  - Straight-axis macrocycle pore clearance (`measure_macrocycle` in `scripts/analysis/run_3d_complementarity.py`) evaluates the widest `> 2.0 A` infinite cylinder parallel to the macrocycle ring normal within `1.5 A` of the centroid (`0.1 A` grid) against all van der Waals spheres including rim substituents, providing a conservative lower bound on through-cavity accessibility; ratios in `c4_*` (`guest_to_ringband_cyl_vol_ratio_*`) divide guest volume by that narrow ring-band waist cylinder rather than total host cavity volume. Formal unsaturation features in `c1_*` (`1 + C - 0.5*(H + halogens - N)`) are evaluated directly on active-fragment atom counts alongside formal net charge.

## Standalone Verification vs. Archival Training Entry Points

| Stage | Script Entry Point | Runs From Clean Clone? | Additional Upstream Inputs / Hardware Required for Scratch Retraining |
| --- | --- | --- | --- |
| **Cold-Start Verifier** | `python verify_reproducibility_v2.py` | **Yes (`<15 s`, 1 CPU)** | None (`requirements-verify.txt` only; verifies all packaged tables, splits, and parquets) |
| **Stage 1: Curation & ITC Scale** | `curation/build_curation_package.py`, `scripts/core_benchmark/build_external_itc_harmonized.py` | Archival | Raw upstream SupraBench release cache and pinned OpenFF Taproom / SAMPL6-9 git checkouts |
| **Stage 2: Core 35-Fold Benchmark** | `scripts/core_benchmark/run_inductive_benchmark.py`, `run_external_and_treeshap_analyses.py` | Archival | Precomputed graph/tabular feature caches and CUDA GPU (`requirements-archival.txt`) |
| **Stage 3: Foundation Encoders** | `scripts/analysis/run_foundation_models.py` | Archival | Pinned HuggingFace / GitHub weights (`ChemBERTa-2`, `MoLFormer-XL`, `Uni-Mol`) and CUDA GPU |
| **Stage 4: 3D & Chemistry Analyses** | `scripts/analysis/run_3d_complementarity.py`, `run_supramolecular_chemistry.py` | Archival | Pinned upstream Taproom/SAMPL host SDF repositories and multi-core CPU (`requirements-archival.txt`) |
| **Stage 5: Conformal & Calibration** | `scripts/analysis/run_conformal_and_calibration.py` | Archival | Inner-fold neural out-of-fold cache and `requirements-archival.txt` |
| **Figures** | `scripts/figures/render_jcim_figures.py` | Archival | Pre-rendered `600 DPI` PyMOL 3.2 ray-traced 3D structure PNG cache (`assets_3d_cache/`) |

## Licensing

Original software and scripts are licensed under the MIT License (`LICENSES/MIT.txt`). Benchmark-derived tables, splits, saved predictions, and figures are licensed under CC BY 4.0 (`LICENSES/CC-BY-4.0.txt`) with retained attribution to SupraBench, SupraBank, OpenFF Taproom, and SAMPL6-SAMPL9. Verbatim upstream third-party license texts are archived under `LICENSES/third_party/`. See `LICENSING.md`, `THIRD_PARTY.md`, and `FILE_LICENSES.tsv`.
