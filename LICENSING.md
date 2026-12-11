# File-Level Licensing (v2.0.0)

Every file in this repository carries an explicit SPDX license assignment in [FILE_LICENSES.tsv](FILE_LICENSES.tsv) and a raw-byte SHA-256 checksum in [PUBLIC_REPO_V2_MANIFEST.json](PUBLIC_REPO_V2_MANIFEST.json) (`PUBLIC_REPO_V2_MANIFEST.json` hashes all other packaged files, including `FILE_LICENSES.tsv`).

- **Original Software and Documentation (`MIT`):** All Python benchmark, curation, 3D conformer, foundation-model, conformal calibration, figure-rendering, and cold-start verification scripts (`scripts/`, `curation/build_curation_package.py`, `verify_reproducibility_v2.py`, lockfiles, CI workflow, and top-level documentation) are Copyright (c) 2026 Yue Zhang under the [MIT License](LICENSES/MIT.txt).
- **Curated Tables, Splits, Predictions, and Figures (`CC-BY-4.0`):** Benchmark-derived CSV, TSV, JSON, Parquet, PNG, and PDF artifacts (`data/`, `curation/`, `results/`, `figures/`) are distributed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt) with retained upstream attribution to SupraBench, SupraBank, OpenFF Taproom, and SAMPL6-SAMPL9.
- **License Texts (`file_role = license_text`, `spdx_license = NOASSERTION`):** Author MIT license text (`LICENSES/MIT.txt`), CC BY 4.0 text (`LICENSES/CC-BY-4.0.txt`), and verbatim upstream repository licenses (`LICENSES/third_party/`) are marked with `file_role = license_text`.
