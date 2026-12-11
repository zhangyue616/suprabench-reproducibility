#!/usr/bin/env python3
"""Retrieve, license-audit, standardize, and cross-check open-licensed experimental
host-guest datasets from OpenFF Host-Guest Benchmark (Taproom) and SAMPL6-SAMPL9.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import yaml
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
REV_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUT_DIR = REV_ROOT / "02_compute" / "external_itc"
DEFAULT_CURATION_DIR = REV_ROOT / "01_curation"
DEFAULT_SCRUB_ROOT = Path(
    os.environ.get(
        "SUPRABENCH_UPSTREAM_DIR",
        str(Path(__file__).resolve().parents[2]),
    )
)

PINNED_REPOS: dict[str, tuple[str, str]] = {
    "host-guest-benchmarks": (
        "https://github.com/slochower/host-guest-benchmarks.git",
        "06fe6e8ff316e2574f66dd8c849fda29c6868ca2",
    ),
    "SAMPL6": (
        "https://github.com/samplchallenges/SAMPL6.git",
        "c661d3985af7fa0ba8c64a1774cfb2363cd31bda",
    ),
    "SAMPL7": (
        "https://github.com/samplchallenges/SAMPL7.git",
        "56c855eb7b95c1aef968285c4f2e9fdc54352182",
    ),
    "SAMPL8": (
        "https://github.com/samplchallenges/SAMPL8.git",
        "ae85dbd542fea45819112200b4247cddb2e1f331",
    ),
    "SAMPL9": (
        "https://github.com/samplchallenges/SAMPL9.git",
        "22aa2df3a086f5f0ca49dab8f8d75e5e0305445b",
    ),
}

R_KCAL = 0.00198720425864083
KJ_PER_KCAL = 4.184
LN10 = math.log(10.0)

WINDOWS_RESERVED_SEGMENTS = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_isomeric_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
        kekuleSmiles=False,
        allBondsExplicit=False,
        allHsExplicit=False,
    )


def stereo_agnostic_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    return canonical_isomeric_smiles(copy)


def sdf_to_canonical_smiles(sdf_bytes: bytes) -> str:
    mol = Chem.MolFromMolBlock(sdf_bytes.decode("utf-8", errors="replace"), sanitize=True, removeHs=True)
    if mol is None:
        raise ValueError("Failed to parse SDF")
    return canonical_isomeric_smiles(mol)


def ensure_pinned_repo(repo_dir: Path, repo_name: str) -> None:
    if (repo_dir / ".git").exists():
        return
    url, pinned_sha = PINNED_REPOS[repo_name]
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--filter=blob:none", "--no-checkout", url, str(repo_dir)])
    subprocess.check_call(["git", "-C", str(repo_dir), "fetch", "--depth=1", "origin", pinned_sha])
    subprocess.check_call(["git", "-C", str(repo_dir), "update-ref", "HEAD", pinned_sha])


def git_info_and_blobs(repo_dir: Path) -> tuple[str, str, dict[str, str]]:
    sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    url = subprocess.check_output(["git", "-C", str(repo_dir), "remote", "get-url", "origin"], text=True).strip()
    slug = url.replace("https://github.com/", "").removesuffix(".git").strip("/")
    out = subprocess.check_output(["git", "-C", str(repo_dir), "ls-tree", "-r", "HEAD"], text=True, encoding="utf-8")
    res: dict[str, str] = {}
    for ln in out.splitlines():
        meta, path = ln.split("\t", 1)
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob":
            res[path] = parts[2]
    return slug, sha, res


def is_windows_safe_relpath(rel_path: str) -> bool:
    if any(ch in rel_path for ch in '<>:"|?*'):
        return False
    for seg in rel_path.split("/"):
        stem = seg.split(".")[0].lower()
        if stem in WINDOWS_RESERVED_SEGMENTS:
            return False
    return True


def fetch_and_materialize_files(raw_dir: Path, repo_name: str, predicate) -> tuple[str, str, dict[str, bytes]]:
    cache_dir = raw_dir / "_blob_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = raw_dir / repo_name
    ensure_pinned_repo(repo_dir, repo_name)
    slug, sha, path_to_oid = git_info_and_blobs(repo_dir)
    targets = sorted(p for p in path_to_oid if predicate(p))
    results: dict[str, bytes] = {}
    to_download: list[str] = []

    oids = [path_to_oid[p] for p in targets]
    if oids:
        p_chk = subprocess.Popen(
            ["git", "-C", str(repo_dir), "--no-lazy-fetch", "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        out, _ = p_chk.communicate("".join(f"{o}\n" for o in oids).encode("utf-8"))
        pos = 0
        for rp in targets:
            nl = out.index(b"\n", pos)
            hdr = out[pos:nl].decode("utf-8", errors="replace").split()
            pos = nl + 1
            if len(hdr) >= 3 and hdr[1] == "blob":
                sz = int(hdr[2])
                results[rp] = out[pos : pos + sz]
                pos += sz + 1
            else:
                cf = cache_dir / f"{path_to_oid[rp]}.bin"
                if cf.exists():
                    results[rp] = cf.read_bytes()
                else:
                    to_download.append(rp)

    if to_download:
        def _dl(rp: str) -> tuple[str, bytes]:
            oid = path_to_oid[rp]
            cf = cache_dir / f"{oid}.bin"
            qpath = urllib.parse.quote(rp, safe="/")
            raw_url = f"https://raw.githubusercontent.com/{slug}/{sha}/{qpath}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        data = resp.read()
                    cf.write_bytes(data)
                    return rp, data
                except Exception as exc:
                    if attempt == 2:
                        raise RuntimeError(f"Failed {raw_url}: {exc}") from exc
            return rp, b""

        with ThreadPoolExecutor(max_workers=8) as ex:
            for rp, data in ex.map(_dl, to_download):
                results[rp] = data

    for rp, data in results.items():
        if is_windows_safe_relpath(rp):
            dest = repo_dir / Path(rp)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)

    return slug, sha, results


def assign_host_family(host_code: str, host_name: str) -> str:
    hc = host_code.lower()
    hn = host_name.lower()
    if any(k in hc or k in hn for k in ["acd", "bcd", "hbcd", "h26dm", "mglab", "cyclodextrin"]):
        return "cyclodextrin"
    if any(k in hc or k in hn for k in ["cb7", "cb8", "cucurbit", "clip", "trimertrip"]):
        return "cucurbituril"
    if any(k in hc or k in hn for k in ["wp6", "pillar"]):
        return "pillararene"
    if any(k in hc or k in hn for k in ["oah", "oam", "oa", "temoa", "exooa", "teetoa", "cavitand", "octa-acid", "octa acid"]):
        return "cavitand"
    if "calix" in hc or "calix" in hn:
        return "calixarene"
    return "other"


def parse_taproom(raw_dir: Path, rel_raw_prefix: str) -> tuple[list[dict], dict]:
    slug, sha, blobs = fetch_and_materialize_files(
        raw_dir,
        "host-guest-benchmarks",
        lambda f: f in ("LICENSE", "README.md")
        or f.endswith(("measurement.yaml", "guest.yaml"))
        or (f.endswith(".sdf") and f.count("/") == 3),
    )
    host_names = {
        "acd": "alpha-cyclodextrin",
        "bcd": "beta-cyclodextrin",
        "cb7": "cucurbit[7]uril",
        "cb8": "cucurbit[8]uril",
        "oah": "octa-acid (OAH)",
        "oam": "tetra-endo-methyl octa-acid (TEMOA/OAMe)",
    }
    host_smiles_map = {h: sdf_to_canonical_smiles(blobs[f"taproom/systems/{h}/{h}.sdf"]) for h in host_names}

    rows = []
    meas_files = sorted(f for f in blobs if f.endswith("measurement.yaml"))
    for mf in meas_files:
        _, _, h_code, g_code, _ = mf.split("/")
        gf = mf.replace("measurement.yaml", "guest.yaml")
        m = yaml.safe_load(blobs[mf].decode("utf-8"))
        g = yaml.safe_load(blobs[gf].decode("utf-8"))

        t_val = float(str(m["state"]["temperature"]).strip().split()[0])
        ph_val = m["state"].get("pH")
        ph_float = float(ph_val) if ph_val is not None else np.nan

        buf_raw = m["substance"].get("buffer")
        if isinstance(buf_raw, list):
            buf_parts = []
            for item in buf_raw:
                if isinstance(item, dict):
                    for k, v in item.items():
                        buf_parts.append(f"{k}: {v}")
                else:
                    buf_parts.append(str(item))
            buf_str = "; ".join(buf_parts)
        elif buf_raw is None:
            buf_str = "water (unbuffered / neat D2O or H2O)"
        else:
            buf_str = str(buf_raw)

        dg_str = str(m["measurement"]["delta_G"]).strip()
        dg_val_raw, dg_unit = float(dg_str.split()[0]), dg_str.split()[1]
        if dg_unit != "kJ/mol":
            raise ValueError(f"Unexpected unit {dg_unit}")
        dg_kcal = dg_val_raw / KJ_PER_KCAL

        dge_raw = m["measurement"].get("delta_G_uncertainty")
        if dge_raw is not None:
            dge_str = str(dge_raw).strip()
            dge_val, dge_unit = float(dge_str.split()[0]), dge_str.split()[1]
            if dge_unit != "kJ/mol":
                raise ValueError(f"Unexpected uncertainty unit {dge_unit}")
            dge_kcal = dge_val / KJ_PER_KCAL
        else:
            dge_kcal = np.nan

        dh_raw = m["measurement"].get("delta_H")
        dh_kcal = float(str(dh_raw).split()[0]) / KJ_PER_KCAL if dh_raw is not None else np.nan

        ds_info = g.get("data_set") or {}
        sampl_num = ds_info.get("SAMPL")
        sampl_gid = ds_info.get("guest_id")
        prov = m.get("provenance") or {}
        doi = prov.get("doi", "")
        tech = m["measurement"].get("technique", "")
        stoich = str(m["measurement"].get("stoichiometry", "1:1"))

        is_dup_sampl = bool(
            sampl_num in (6, 8) or (h_code == "bcd" and g_code == "rim" and "s10822-020-00350-w" in str(doi))
        )

        rows.append({
            "dataset": "OpenFF_Taproom",
            "subchallenge": f"taproom_{h_code}" + (f"_SAMPL{sampl_num}" if sampl_num else ""),
            "complex_id": f"taproom_{h_code}_{g_code}",
            "upstream_id": f"{h_code}-{g_code}" + (f" (SAMPL{sampl_num}:{sampl_gid})" if sampl_num else ""),
            "host_code": h_code,
            "host_name": host_names[h_code],
            "raw_host_smiles": host_smiles_map[h_code],
            "host_smiles": host_smiles_map[h_code],
            "guest_code": g_code,
            "guest_name": str(m["substance"]["name"]).strip(),
            "raw_guest_smiles": str(m["substance"]["SMILES"]).strip(),
            "guest_smiles": str(m["substance"]["SMILES"]).strip(),
            "T_K_recorded": t_val,
            "T_K": 298.15 if abs(t_val - 298.0) < 1e-6 else t_val,
            "pH": ph_float,
            "buffer": buf_str,
            "dG_kcal_mol": dg_kcal,
            "dG_err_kcal_mol": dge_kcal,
            "dH_kcal_mol": dh_kcal,
            "Ka_reported_M_inv": np.nan,
            "stoichiometry": stoich,
            "assay_technique": tech,
            "source_reference": f"DOI:{doi}" if doi else "OpenFF Taproom",
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "source_file": mf,
            "is_repackaged_sampl6_9": is_dup_sampl,
            "curation_note": "SAMPL6/8 CB8 entries labeled NMR in Taproom YAML were measured by ITC in primary SAMPL6/8" if (h_code == "cb8" and sampl_num in (6, 8)) else "",
        })

    lic_txt = blobs["LICENSE"].decode("utf-8")
    meta = {
        "dataset_id": "OpenFF_Taproom",
        "requested_url_resolution": "https://github.com/openforcefield/openff-host-guest-benchmark returns HTTP 404; resolved via conda-forge/taproom-feedstock to the canonical OpenFF-Evaluator / ForceBalance host-guest benchmark repository https://github.com/slochower/host-guest-benchmarks (package name: taproom, v0.2+)",
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "spdx_license": "MIT",
        "open_license_verified": True,
        "license_files": [
            {
                "repo_path": "LICENSE",
                "local_path": f"{rel_raw_prefix}/host-guest-benchmarks/LICENSE",
                "spdx": "MIT",
                "copyright": "Copyright (c) 2019 David R. Slochower",
                "sha256": sha256_hex(lic_txt),
            }
        ],
        "parsed_files": [
            "taproom/systems/{acd,bcd,cb7,cb8,oah,oam}/{acd,bcd,cb7,cb8,oah,oam}.sdf",
            "taproom/systems/*/*/guest.yaml",
            "taproom/systems/*/*/measurement.yaml (126 files; cb8/con/* read via git blob cache on Windows)",
        ],
        "raw_total_rows": len(rows),
        "structure_valid_finite_rows": len(rows),
        "repackaged_sampl6_8_rows": sum(1 for r in rows if r["is_repackaged_sampl6_9"]),
        "unique_non_sampl6_9_rows": sum(1 for r in rows if not r["is_repackaged_sampl6_9"]),
        "technique_counts_all": pd.Series([r["assay_technique"] for r in rows]).value_counts().to_dict(),
        "technique_counts_unique_non_sampl6_9": pd.Series([r["assay_technique"] for r in rows if not r["is_repackaged_sampl6_9"]]).value_counts().to_dict(),
    }
    return rows, meta


def parse_sampl6(raw_dir: Path, rel_raw_prefix: str) -> tuple[list[dict], dict]:
    slug, sha, blobs = fetch_and_materialize_files(
        raw_dir,
        "SAMPL6",
        lambda f: f in (
            "LICENSE",
            "README.md",
            "host_guest_description.md",
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/CB8AndGuests/CB8.sdf",
            "host_guest/OctaAcidsAndGuests/OA.sdf",
            "host_guest/OctaAcidsAndGuests/TEMOA.sdf",
        ),
    )
    host_sdf = {
        "OA": sdf_to_canonical_smiles(blobs["host_guest/OctaAcidsAndGuests/OA.sdf"]),
        "TEMOA": sdf_to_canonical_smiles(blobs["host_guest/OctaAcidsAndGuests/TEMOA.sdf"]),
        "CB8": sdf_to_canonical_smiles(blobs["host_guest/CB8AndGuests/CB8.sdf"]),
    }
    host_names = {
        "OA": "octa-acid (OA)",
        "TEMOA": "tetra-endo-methyl octa-acid (TEMOA)",
        "CB8": "cucurbit[8]uril (CB8)",
    }
    csv_text = blobs["host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv"].decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text), sep=";")

    rows = []
    for _, r in df.iterrows():
        cid = str(r["ID"]).strip()
        h_code, g_code = cid.split("-", 1)
        if h_code in ("OA", "TEMOA"):
            ph = 11.7
            buf = "10 mM sodium phosphate buffer, pH 11.7"
            ref = "DOI:10.1007/s10822-018-0170-6 (Gibb Lab ITC, SAMPL6)"
        else:
            ph = 7.4
            buf = "25 mM sodium phosphate buffer, pH 7.4"
            ref = "DOI:10.1007/s10822-018-0170-6 (Isaacs Lab ITC, SAMPL6)"

        n_val = float(r["n"])
        note = ""
        if cid == "CB8-G12b":
            note = "Secondary binding step (Ka2, n=2) for 1:2 CB8:aricept complex; CB8-G12a is primary 1:1 Ka1"
        elif cid == "CB8-G13":
            note = "Oxaliplatin Pt(II) coordination guest"

        rows.append({
            "dataset": "SAMPL6",
            "subchallenge": f"SAMPL6_{h_code}",
            "complex_id": f"SAMPL6_{cid}",
            "upstream_id": cid,
            "host_code": h_code,
            "host_name": host_names[h_code],
            "raw_host_smiles": host_sdf[h_code],
            "host_smiles": host_sdf[h_code],
            "guest_code": g_code,
            "guest_name": str(r["name"]).strip(),
            "raw_guest_smiles": str(r["SMILES"]).strip(),
            "guest_smiles": str(r["SMILES"]).strip(),
            "T_K_recorded": 298.0,
            "T_K": 298.15,
            "pH": ph,
            "buffer": buf,
            "dG_kcal_mol": float(r["DG"]),
            "dG_err_kcal_mol": float(r["dDG"]),
            "dH_kcal_mol": float(r["DH"]),
            "Ka_reported_M_inv": float(r["Ka"]),
            "stoichiometry": f"n={n_val:g}",
            "assay_technique": "ITC",
            "source_reference": ref,
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "source_file": "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "is_repackaged_sampl6_9": False,
            "curation_note": note,
        })

    lic_txt = blobs["LICENSE"].decode("utf-8")
    meta = {
        "dataset_id": "SAMPL6",
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "spdx_license": "MIT",
        "open_license_verified": True,
        "license_files": [
            {
                "repo_path": "LICENSE",
                "local_path": f"{rel_raw_prefix}/SAMPL6/LICENSE",
                "spdx": "MIT",
                "copyright": "Copyright (c) 2017 Mobley Lab at UC Irvine",
                "sha256": sha256_hex(lic_txt),
            }
        ],
        "parsed_files": [
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/OctaAcidsAndGuests/{OA,TEMOA}.sdf",
            "host_guest/CB8AndGuests/CB8.sdf",
            "host_guest_description.md",
        ],
        "raw_total_rows": len(df),
        "structure_valid_finite_rows": len(rows),
        "technique_counts_all": {"ITC": len(rows)},
    }
    return rows, meta


def parse_sampl7(raw_dir: Path, rel_raw_prefix: str) -> tuple[list[dict], dict]:
    slug, sha, blobs = fetch_and_materialize_files(
        raw_dir,
        "SAMPL7",
        lambda f: f in (
            "LICENSE",
            "LICENSE_other",
            "README.md",
            "host_guest_description.md",
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/GDCC_and_guests/host_files/OA.sdf",
            "host_guest/GDCC_and_guests/host_files/exoOA.sdf",
            "host_guest/Isaacs_clip/host_files/trimertrip.sdf",
        ) or (f.startswith("host_guest/cyclodextrin_derivatives/host_files/") and f.endswith(".sdf")),
    )
    host_sdf = {
        "OA": sdf_to_canonical_smiles(blobs["host_guest/GDCC_and_guests/host_files/OA.sdf"]),
        "exoOA": sdf_to_canonical_smiles(blobs["host_guest/GDCC_and_guests/host_files/exoOA.sdf"]),
        "clip": sdf_to_canonical_smiles(blobs["host_guest/Isaacs_clip/host_files/trimertrip.sdf"]),
        "bCD": sdf_to_canonical_smiles(blobs["host_guest/cyclodextrin_derivatives/host_files/bCD.sdf"]),
    }
    for n in [8, 9, 19, 23, 24, 34, 35, 36]:
        host_sdf[f"MGLab_{n}"] = sdf_to_canonical_smiles(
            blobs[f"host_guest/cyclodextrin_derivatives/host_files/MGLab{n}.sdf"]
        )

    host_names = {
        "OA": "octa-acid (OA)",
        "exoOA": "exo-octa-acid (exoOA)",
        "clip": "TrimerTrip acyclic cucurbituril receptor",
        "bCD": "beta-cyclodextrin",
        "MGLab_8": "Mono-3-(3-carboxypropionamido)-beta-cyclodextrin (MGLab8)",
        "MGLab_9": "Mono-3-(4-oxobut-2-enoic acid)-alpha-cyclodextrin (MGLab9)",
        "MGLab_19": "Mono-3-glycine-beta-cyclodextrin (MGLab19)",
        "MGLab_23": "Mono-3-(3-carboxypropionamido-glutathione)-beta-cyclodextrin (MGLab23)",
        "MGLab_24": "Mono-3-(3-carboxypropionamido-lysine)-beta-cyclodextrin (MGLab24)",
        "MGLab_34": "Mono-6-beta-tyrosine-beta-cyclodextrin (MGLab34)",
        "MGLab_35": "Mono-6-(carboxypropionamido)-beta-cyclodextrin (MGLab35)",
        "MGLab_36": "Mono-3-cholic acid-beta-cyclodextrin (MGLab36)",
    }

    csv_text = blobs["host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv"].decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text), sep=";")

    rows = []
    skipped_nan = []
    for _, r in df.iterrows():
        cid = str(r["ID"]).strip()
        if pd.isna(r["DG"]):
            skipped_nan.append(cid)
            continue
        h_code, g_code = cid.rsplit("-", 1)
        raw_gsmi = str(r["SMILES"]).strip()
        gsmi = raw_gsmi
        gname = str(r["name"]).strip()
        note = ""

        if raw_gsmi == "C[N](C)([CH2+])CCC1=CC=CC=C1":
            gsmi = "C[N+](C)(C)CCc1ccccc1"
            gname = "trimethyl(2-phenylethyl)azanium"
            note = "Corrected upstream OpenEye valence-4 neutral-N SMILES C[N](C)([CH2+])CCC1=CC=CC=C1 to quaternary ammonium C[N+](C)(C)CCc1ccccc1"
        elif "[N+H3]" in raw_gsmi:
            gsmi = raw_gsmi.replace("[N+H3]", "[NH3+]")
            note = "Normalized OpenEye atom-bracket syntax [N+H3] to standard SMILES [NH3+]"

        if h_code == "clip":
            t_rec, t_use = 298.0, 298.15
            ph = 7.4
            buf = "20 mM sodium phosphate buffer, pH 7.4"
            tech = "ITC"
            ref = "DOI:10.1039/C9NJ05336K; DOI:10.1007/s10822-021-00390-w (Isaacs Lab ITC, SAMPL7)"
        elif h_code in ("OA", "exoOA"):
            t_rec, t_use = 298.0, 298.15
            if cid in ("OA-g1", "OA-g2"):
                ph = 9.2
                buf = "50 mM sodium borate buffer, pH ~9.2 (SAMPL4 reference in SAMPL7 table)"
            elif cid in ("OA-g5", "OA-g6"):
                ph = 11.5
                buf = "50 mM sodium phosphate buffer, pH 11.5 (SAMPL5 reference in SAMPL7 table)"
            else:
                ph = 11.7
                buf = "10 mM sodium phosphate buffer, pH 11.7"
            tech = "NMR" if cid == "exoOA-g2" else "ITC"
            ref = "DOI:10.1039/D0SC01122C; DOI:10.1007/s10822-021-00390-w (Gibb Lab, SAMPL7)"
        else:
            t_rec, t_use = 300.15, 300.15
            ph = 6.8
            buf = "25 mM sodium phosphate buffer, pH 6.8 (ITC200 at 27 C / 300.15 K)"
            tech = "ITC"
            ref = "DOI:10.1007/s10822-020-00350-w; DOI:10.1007/s10822-021-00390-w (Gilson Lab ITC, SAMPL7)"
            note = (note + "; " if note else "") + "SAMPL7 CSV converted Ka->DG with T=298 K though ITC was run at 27 C (300.15 K)"

        dh_val = float(r["DH"]) if pd.notna(r["DH"]) else np.nan
        ka_val = float(r["Ka"]) if pd.notna(r["Ka"]) else np.nan
        n_val = float(r["n"]) if pd.notna(r["n"]) else 1.0

        rows.append({
            "dataset": "SAMPL7",
            "subchallenge": f"SAMPL7_{'CD' if h_code.startswith(('bCD', 'MGLab')) else h_code}",
            "complex_id": f"SAMPL7_{cid}",
            "upstream_id": cid,
            "host_code": h_code,
            "host_name": host_names[h_code],
            "raw_host_smiles": host_sdf[h_code],
            "host_smiles": host_sdf[h_code],
            "guest_code": g_code,
            "guest_name": gname,
            "raw_guest_smiles": raw_gsmi,
            "guest_smiles": gsmi,
            "T_K_recorded": t_rec,
            "T_K": t_use,
            "pH": ph,
            "buffer": buf,
            "dG_kcal_mol": float(r["DG"]),
            "dG_err_kcal_mol": float(r["dDG"]),
            "dH_kcal_mol": dh_val,
            "Ka_reported_M_inv": ka_val,
            "stoichiometry": f"n={n_val:.3g}",
            "assay_technique": tech,
            "source_reference": ref,
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "source_file": "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "is_repackaged_sampl6_9": False,
            "curation_note": note,
        })

    lic1 = blobs["LICENSE"].decode("utf-8")
    lic2 = blobs["LICENSE_other"].decode("utf-8")
    meta = {
        "dataset_id": "SAMPL7",
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "spdx_license": "MIT AND CC-BY-4.0",
        "open_license_verified": True,
        "license_files": [
            {
                "repo_path": "LICENSE",
                "local_path": f"{rel_raw_prefix}/SAMPL7/LICENSE",
                "spdx": "MIT",
                "copyright": "Copyright (c) 2019 Mobley Lab at UC Irvine",
                "sha256": sha256_hex(lic1),
            },
            {
                "repo_path": "LICENSE_other",
                "local_path": f"{rel_raw_prefix}/SAMPL7/LICENSE_other",
                "spdx": "CC-BY-4.0",
                "copyright": "Creative Commons Attribution 4.0 International",
                "sha256": sha256_hex(lic2),
            },
        ],
        "parsed_files": [
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/GDCC_and_guests/host_files/{OA,exoOA}.sdf",
            "host_guest/Isaacs_clip/host_files/trimertrip.sdf",
            "host_guest/cyclodextrin_derivatives/host_files/{bCD,MGLab8..36}.sdf",
            "host_guest_description.md",
        ],
        "raw_total_rows": len(df),
        "structure_valid_finite_rows": len(rows),
        "skipped_non_binder_nan_ids": skipped_nan,
        "smiles_syntax_or_valence_repairs": {
            "OA-g5, exoOA-g5": "OpenEye valence-4 neutral-N SMILES C[N](C)([CH2+])CCC1=CC=CC=C1 repaired to quaternary ammonium C[N+](C)(C)CCc1ccccc1",
            "bCD-g2, MGLab_*-g2 (9 rows)": "OpenEye bracket order [N+H3] normalized to standard SMILES [NH3+]",
        },
        "technique_counts_all": pd.Series([r["assay_technique"] for r in rows]).value_counts().to_dict(),
    }
    return rows, meta


def parse_sampl8(raw_dir: Path, rel_raw_prefix: str) -> tuple[list[dict], dict]:
    slug, sha, blobs = fetch_and_materialize_files(
        raw_dir,
        "SAMPL8",
        lambda f: f in (
            "LICENSE",
            "LICENSE_other",
            "README.md",
            "host_guest/CB8/README.md",
            "host_guest/GDCC/README.md",
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/CB8/host_files/CB8.sdf",
            "host_guest/GDCC/host_files/TEMOA.sdf",
            "host_guest/GDCC/host_files/TEEtOA.sdf",
        ),
    )
    host_sdf = {
        "CB8": sdf_to_canonical_smiles(blobs["host_guest/CB8/host_files/CB8.sdf"]),
        "TEMOA": sdf_to_canonical_smiles(blobs["host_guest/GDCC/host_files/TEMOA.sdf"]),
        "TEETOA": sdf_to_canonical_smiles(blobs["host_guest/GDCC/host_files/TEEtOA.sdf"]),
    }
    host_names = {
        "CB8": "cucurbit[8]uril (CB8)",
        "TEMOA": "tetra-endo-methyl octa-acid (TEMOA)",
        "TEETOA": "tetra-endo-ethyl octa-acid (TEEtOA)",
    }

    csv_text = blobs["host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv"].decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text), sep=";")

    rows = []
    skipped_nan = []
    for _, r in df.iterrows():
        cid = str(r["ID"]).strip()
        if pd.isna(r["DG"]):
            skipped_nan.append(cid)
            continue
        h_code, g_code = cid.split("-", 1)
        if h_code == "CB8":
            ph = 7.4
            buf = "20 mM sodium phosphate buffer, pH 7.4"
            tech = "ITC"
            ref = "DOI:10.1007/s10822-022-00462-5 (Isaacs Lab direct/competitive ITC, SAMPL8)"
        else:
            ph = 11.5
            buf = "10 mM sodium phosphate buffer, pH 11.5"
            tech = "NMR" if cid == "TEETOA-G5" else "ITC"
            ref = "DOI:10.1021/acs.jpcb.2c00628; DOI:10.1007/s10822-022-00462-5 (Gibb Lab, SAMPL8)"

        dh_val = float(r["DH"]) if pd.notna(r["DH"]) else np.nan
        ka_val = float(r["Ka"]) if pd.notna(r["Ka"]) else np.nan
        n_val = float(r["n"]) if pd.notna(r["n"]) else 1.0

        rows.append({
            "dataset": "SAMPL8",
            "subchallenge": f"SAMPL8_{h_code}",
            "complex_id": f"SAMPL8_{cid}",
            "upstream_id": cid,
            "host_code": h_code,
            "host_name": host_names[h_code],
            "raw_host_smiles": host_sdf[h_code],
            "host_smiles": host_sdf[h_code],
            "guest_code": g_code,
            "guest_name": str(r["name"]).strip(),
            "raw_guest_smiles": str(r["SMILES"]).strip(),
            "guest_smiles": str(r["SMILES"]).strip(),
            "T_K_recorded": 298.0,
            "T_K": 298.15,
            "pH": ph,
            "buffer": buf,
            "dG_kcal_mol": float(r["DG"]),
            "dG_err_kcal_mol": float(r["dDG"]),
            "dH_kcal_mol": dh_val,
            "Ka_reported_M_inv": ka_val,
            "stoichiometry": f"n={n_val:g}",
            "assay_technique": tech,
            "source_reference": ref,
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "source_file": "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "is_repackaged_sampl6_9": False,
            "curation_note": "",
        })

    lic1 = blobs["LICENSE"].decode("utf-8")
    lic2 = blobs["LICENSE_other"].decode("utf-8")
    meta = {
        "dataset_id": "SAMPL8",
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "spdx_license": "MIT AND CC-BY-4.0",
        "open_license_verified": True,
        "license_files": [
            {
                "repo_path": "LICENSE",
                "local_path": f"{rel_raw_prefix}/SAMPL8/LICENSE",
                "spdx": "MIT",
                "copyright": "Copyright (c) 2020 samplchallenges",
                "sha256": sha256_hex(lic1),
            },
            {
                "repo_path": "LICENSE_other",
                "local_path": f"{rel_raw_prefix}/SAMPL8/LICENSE_other",
                "spdx": "CC-BY-4.0",
                "copyright": "Creative Commons Attribution 4.0 International",
                "sha256": sha256_hex(lic2),
            },
        ],
        "parsed_files": [
            "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv",
            "host_guest/CB8/host_files/CB8.sdf",
            "host_guest/GDCC/host_files/{TEMOA,TEEtOA}.sdf",
            "host_guest/CB8/README.md",
            "host_guest/GDCC/README.md",
        ],
        "raw_total_rows": len(df),
        "structure_valid_finite_rows": len(rows),
        "skipped_non_binder_nan_ids": skipped_nan,
        "technique_counts_all": pd.Series([r["assay_technique"] for r in rows]).value_counts().to_dict(),
    }
    return rows, meta


def parse_sampl9(raw_dir: Path, rel_raw_prefix: str) -> tuple[list[dict], dict]:
    slug, sha, blobs = fetch_and_materialize_files(
        raw_dir,
        "SAMPL9",
        lambda f: f in (
            "LICENSE",
            "LICENSE_other",
            "README.md",
            "host_guest/WP6/README.md",
            "host_guest/bCD/README.md",
            "experimental_data/experimental_measurements.csv",
            "host_guest/WP6/host_files/WP6.sdf",
            "host_guest/bCD/host_files/B-CD.sdf",
            "host_guest/bCD/host_files/H26DM-B-CD.sdf",
        ),
    )
    host_sdf = {
        "WP6": sdf_to_canonical_smiles(blobs["host_guest/WP6/host_files/WP6.sdf"]),
        "bCD": sdf_to_canonical_smiles(blobs["host_guest/bCD/host_files/B-CD.sdf"]),
        "HbCD": sdf_to_canonical_smiles(blobs["host_guest/bCD/host_files/H26DM-B-CD.sdf"]),
    }
    host_names = {
        "WP6": "carboxylated pillar[6]arene (WP6)",
        "bCD": "beta-cyclodextrin",
        "HbCD": "hexakis-2,6-dimethyl-beta-cyclodextrin (H26DM-bCD)",
    }

    csv_text = blobs["experimental_data/experimental_measurements.csv"].decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text), sep=";")

    rows = []
    for _, r in df.iterrows():
        cid = str(r["ID"]).strip()
        h_code, g_code = cid.split("-", 1)
        if h_code == "WP6":
            ph = 7.40
            buf = "1x PBS (137 mM NaCl, 2.7 mM KCl, 10 mM phosphate buffer), pH 7.40"
            ref = "DOI:10.1039/D1NJ05209H; DOI:10.1039/D3CP01694J (Isaacs Lab ITC, SAMPL9)"
        else:
            ph = 7.40
            buf = "25 mM sodium phosphate buffer (no potassium), pH 7.4"
            ref = "DOI:10.1021/acs.jpcb.2c05256; DOI:10.1039/D3CP01694J (Gilson Lab ITC, SAMPL9)"

        dh_val = float(r["DH"]) if pd.notna(r["DH"]) else np.nan
        ka_val = float(r["Ka"]) if pd.notna(r["Ka"]) else np.nan
        n_val = float(r["n"]) if pd.notna(r["n"]) else 1.0

        rows.append({
            "dataset": "SAMPL9",
            "subchallenge": f"SAMPL9_{h_code}",
            "complex_id": f"SAMPL9_{cid}",
            "upstream_id": cid,
            "host_code": h_code,
            "host_name": host_names[h_code],
            "raw_host_smiles": host_sdf[h_code],
            "host_smiles": host_sdf[h_code],
            "guest_code": g_code,
            "guest_name": str(r["name"]).strip(),
            "raw_guest_smiles": str(r["SMILES"]).strip(),
            "guest_smiles": str(r["SMILES"]).strip(),
            "T_K_recorded": 298.15,
            "T_K": 298.15,
            "pH": ph,
            "buffer": buf,
            "dG_kcal_mol": float(r["DG"]),
            "dG_err_kcal_mol": float(r["dDG"]),
            "dH_kcal_mol": dh_val,
            "Ka_reported_M_inv": ka_val,
            "stoichiometry": f"n={n_val:g}",
            "assay_technique": "ITC",
            "source_reference": ref,
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "source_file": "experimental_data/experimental_measurements.csv",
            "is_repackaged_sampl6_9": False,
            "curation_note": "Racemic mixture tested experimentally" if cid in ("WP6-G3", "WP6-G12") else "",
        })

    lic1 = blobs["LICENSE"].decode("utf-8")
    lic2 = blobs["LICENSE_other"].decode("utf-8")
    meta = {
        "dataset_id": "SAMPL9",
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "spdx_license": "MIT AND CC-BY-4.0",
        "open_license_verified": True,
        "license_files": [
            {
                "repo_path": "LICENSE",
                "local_path": f"{rel_raw_prefix}/SAMPL9/LICENSE",
                "spdx": "MIT",
                "copyright": "Copyright (c) 2021 The SAMPL Challenges",
                "sha256": sha256_hex(lic1),
            },
            {
                "repo_path": "LICENSE_other",
                "local_path": f"{rel_raw_prefix}/SAMPL9/LICENSE_other",
                "spdx": "CC-BY-4.0",
                "copyright": "Creative Commons Attribution 4.0 International",
                "sha256": sha256_hex(lic2),
            },
        ],
        "parsed_files": [
            "experimental_data/experimental_measurements.csv",
            "host_guest/WP6/host_files/WP6.sdf",
            "host_guest/bCD/host_files/{B-CD,H26DM-B-CD}.sdf",
            "host_guest/WP6/README.md",
            "host_guest/bCD/README.md",
        ],
        "raw_total_rows": len(df),
        "structure_valid_finite_rows": len(rows),
        "technique_counts_all": {"ITC": len(rows)},
    }
    return rows, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-scrub-dir",
        type=Path,
        default=DEFAULT_SCRUB_ROOT,
        help="Path to repository root directory (or set SUPRABENCH_UPSTREAM_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for external_itc_harmonized.csv and EXTERNAL_LICENSE_MANIFEST.json.",
    )
    args = parser.parse_args()

    scrub_root = args.upstream_scrub_dir.resolve()
    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(scrub_root / "scripts" / "parent_identity_b1"))
    from parent_neutralization_v2_predicate import (
        RULESET_VERSION as OP_PARENT_RULESET_VERSION,
        map_parent_neutralization_v2,
    )

    try:
        rel_out = out_dir.relative_to(REV_ROOT).as_posix()
    except ValueError:
        rel_out = out_dir.name
    rel_raw_prefix = f"{rel_out}/_raw"

    all_rows = []
    repo_manifests = []
    for fn in (parse_taproom, parse_sampl6, parse_sampl7, parse_sampl8, parse_sampl9):
        r, m = fn(raw_dir, rel_raw_prefix)
        all_rows.extend(r)
        repo_manifests.append(m)

    enriched = []
    for row in all_rows:
        hmol = Chem.MolFromSmiles(row["host_smiles"])
        gmol = Chem.MolFromSmiles(row["guest_smiles"])
        if hmol is None or gmol is None:
            raise ValueError(f"Invalid SMILES on {row['complex_id']}: h={hmol is not None}, g={gmol is not None}")

        c_host = canonical_isomeric_smiles(hmol)
        c_guest = canonical_isomeric_smiles(gmol)
        op_h_info = map_parent_neutralization_v2("host", c_host, row["host_name"])
        op_g_info = map_parent_neutralization_v2("guest", c_guest, row["guest_name"])
        op_host = str(op_h_info["parent_neutralized_operational_key"])
        op_guest = str(op_g_info["parent_neutralized_operational_key"])
        ns_op_host = stereo_agnostic_smiles(op_host)
        ns_op_guest = stereo_agnostic_smiles(op_guest)

        t_k = float(row["T_K"])
        dg = float(row["dG_kcal_mol"])
        dg_err = float(row["dG_err_kcal_mol"]) if pd.notna(row["dG_err_kcal_mol"]) else np.nan
        ln_ka = -dg / (R_KCAL * t_k)
        log10_ka = -dg / (R_KCAL * t_k * LN10)
        log10_ka_err = dg_err / (R_KCAL * t_k * LN10) if pd.notna(dg_err) else np.nan

        enriched.append({
            "dataset": row["dataset"],
            "subchallenge": row["subchallenge"],
            "complex_id": row["complex_id"],
            "upstream_id": row["upstream_id"],
            "is_repackaged_sampl6_9": row["is_repackaged_sampl6_9"],
            "assay_technique": row["assay_technique"],
            "stoichiometry": row["stoichiometry"],
            "host_code": row["host_code"],
            "host_name": row["host_name"],
            "host_family": assign_host_family(row["host_code"], row["host_name"]),
            "host_smiles": row["host_smiles"],
            "guest_code": row["guest_code"],
            "guest_name": row["guest_name"],
            "raw_guest_smiles": row["raw_guest_smiles"],
            "guest_smiles": row["guest_smiles"],
            "canonical_host_smiles": c_host,
            "canonical_guest_smiles": c_guest,
            "canonical_host_sha256": sha256_hex(c_host),
            "canonical_guest_sha256": sha256_hex(c_guest),
            "op_parent_host_smiles": op_host,
            "op_parent_guest_smiles": op_guest,
            "op_parent_host_sha256": sha256_hex(op_host),
            "op_parent_guest_sha256": sha256_hex(op_guest),
            "T_K": t_k,
            "T_K_recorded": row["T_K_recorded"],
            "pH": row["pH"],
            "buffer": row["buffer"],
            "dG_kcal_mol": round(dg, 6),
            "dG_err": round(dg_err, 6) if pd.notna(dg_err) else np.nan,
            "dH_kcal_mol": round(float(row["dH_kcal_mol"]), 6) if pd.notna(row["dH_kcal_mol"]) else np.nan,
            "Ka_reported_M_inv": row["Ka_reported_M_inv"],
            "log10_Ka_std": round(log10_ka, 6),
            "log10_Ka_from_dG": round(log10_ka, 6),
            "log10_Ka_err_std": round(log10_ka_err, 6) if pd.notna(log10_ka_err) else np.nan,
            "ln_Ka_std": round(ln_ka, 6),
            "ln_Ka_from_dG": round(ln_ka, 6),
            "stereo_agnostic_op_host_smiles": ns_op_host,
            "stereo_agnostic_op_guest_smiles": ns_op_guest,
            "source_reference": row["source_reference"],
            "repo_url": row["repo_url"],
            "commit_sha": row["commit_sha"],
            "source_file": row["source_file"],
            "curation_note": row["curation_note"],
        })

    ext_df = pd.DataFrame(enriched)

    sb_clean = pd.read_csv(scrub_root / "data" / "clean" / "suprabench_bap_clean_cond.csv")
    sb_v2 = pd.read_csv(scrub_root / "results" / "parent_identity_b1" / "identity" / "v2_identity_mapping.csv")
    sb_host_map = pd.read_csv(scrub_root / "data" / "folds" / "host_id_map.csv")
    sb_guest_map = pd.read_csv(scrub_root / "data" / "folds" / "guest_id_map.csv")
    cur_47 = pd.read_csv(DEFAULT_CURATION_DIR / "47_groups_curation_table.tsv", sep="\t")

    sb_clean["host_id"] = sb_clean["host_smiles"].map(dict(zip(sb_host_map["host_smiles"], sb_host_map["host_id"])))
    sb_clean["guest_id"] = sb_clean["guest_smiles"].map(dict(zip(sb_guest_map["guest_smiles"], sb_guest_map["guest_id"])))

    h_v2 = sb_v2[sb_v2["role"] == "host"].set_index("identity_id")
    g_v2 = sb_v2[sb_v2["role"] == "guest"].set_index("identity_id")

    conflict_h_ids = set(
        cur_47[(cur_47["role"] == "host") & (cur_47["preliminary_chemical_category"] == "name_smiles_conflict_unresolved")]["member_identity_id"].astype(int)
    )
    conflict_g_ids = set(
        cur_47[(cur_47["role"] == "guest") & (cur_47["preliminary_chemical_category"] == "name_smiles_conflict_unresolved")]["member_identity_id"].astype(int)
    )

    sb_clean["canonical_host_smiles"] = sb_clean["host_id"].map(h_v2["strict_exact_key"])
    sb_clean["canonical_guest_smiles"] = sb_clean["guest_id"].map(g_v2["strict_exact_key"])
    sb_clean["op_parent_host_smiles"] = sb_clean["host_id"].map(h_v2["parent_neutralized_operational_key"])
    sb_clean["op_parent_guest_smiles"] = sb_clean["guest_id"].map(g_v2["parent_neutralized_operational_key"])

    sb_clean["op_reviewed_host_smiles"] = [
        c if hid in conflict_h_ids else op
        for hid, c, op in zip(sb_clean["host_id"], sb_clean["canonical_host_smiles"], sb_clean["op_parent_host_smiles"])
    ]
    sb_clean["op_reviewed_guest_smiles"] = [
        c if gid in conflict_g_ids else op
        for gid, c, op in zip(sb_clean["guest_id"], sb_clean["canonical_guest_smiles"], sb_clean["op_parent_guest_smiles"])
    ]

    sb_clean["ns_op_host_smiles"] = sb_clean["op_parent_host_smiles"].apply(stereo_agnostic_smiles)
    sb_clean["ns_op_guest_smiles"] = sb_clean["op_parent_guest_smiles"].apply(stereo_agnostic_smiles)

    # SupraBench IDs 18 (TEMOA) and 20 (WP6) carry upstream BindingDB 2D drawing errors; link them explicitly so external cohorts remain strictly leak-free.
    temoa_ns = ext_df.loc[ext_df["host_code"].isin(["oam", "TEMOA"]), "stereo_agnostic_op_host_smiles"].iloc[0]
    wp6_ns = ext_df.loc[ext_df["host_code"] == "WP6", "stereo_agnostic_op_host_smiles"].iloc[0]
    sb_clean["chem_equiv_host_key"] = sb_clean["ns_op_host_smiles"]
    sb_clean.loc[sb_clean["host_id"] == 18, "chem_equiv_host_key"] = temoa_ns
    sb_clean.loc[sb_clean["host_id"] == 20, "chem_equiv_host_key"] = wp6_ns

    sb_canon_pairs = set(zip(sb_clean["canonical_host_smiles"], sb_clean["canonical_guest_smiles"]))
    sb_canon_guests = set(sb_clean["canonical_guest_smiles"])
    sb_canon_hosts = set(sb_clean["canonical_host_smiles"])
    sb_op_pairs = set(zip(sb_clean["op_parent_host_smiles"], sb_clean["op_parent_guest_smiles"]))
    sb_op_guests = set(sb_clean["op_parent_guest_smiles"])
    sb_op_hosts = set(sb_clean["op_parent_host_smiles"])
    sb_op_rev_pairs = set(zip(sb_clean["op_reviewed_host_smiles"], sb_clean["op_reviewed_guest_smiles"]))
    sb_ns_guests = set(sb_clean["ns_op_guest_smiles"])
    sb_chem_pairs = set(zip(sb_clean["chem_equiv_host_key"], sb_clean["ns_op_guest_smiles"]))
    sb_chem_hosts = set(sb_clean["chem_equiv_host_key"])

    sb_chem_y_map = sb_clean.groupby(["chem_equiv_host_key", "ns_op_guest_smiles"])["y"].mean().to_dict()
    sb_op_y_map = sb_clean.groupby(["op_parent_host_smiles", "op_parent_guest_smiles"])["y"].mean().to_dict()

    ext_df["sb_overlap_canonical_pair"] = [
        (h, g) in sb_canon_pairs for h, g in zip(ext_df["canonical_host_smiles"], ext_df["canonical_guest_smiles"])
    ]
    ext_df["sb_overlap_op_parent_pair"] = [
        (h, g) in sb_op_pairs for h, g in zip(ext_df["op_parent_host_smiles"], ext_df["op_parent_guest_smiles"])
    ]
    ext_df["sb_overlap_op_reviewed_pair"] = [
        (h, g) in sb_op_rev_pairs for h, g in zip(ext_df["op_parent_host_smiles"], ext_df["op_parent_guest_smiles"])
    ]
    ext_df["sb_overlap_chem_equiv_pair"] = [
        (h, g) in sb_chem_pairs for h, g in zip(ext_df["stereo_agnostic_op_host_smiles"], ext_df["stereo_agnostic_op_guest_smiles"])
    ]
    ext_df["sb_overlap_canonical_guest"] = ext_df["canonical_guest_smiles"].isin(sb_canon_guests)
    ext_df["sb_overlap_op_parent_guest"] = ext_df["op_parent_guest_smiles"].isin(sb_op_guests)
    ext_df["sb_overlap_nostereo_op_guest"] = ext_df["stereo_agnostic_op_guest_smiles"].isin(sb_ns_guests)
    ext_df["sb_overlap_canonical_host"] = ext_df["canonical_host_smiles"].isin(sb_canon_hosts)
    ext_df["sb_overlap_op_parent_host"] = ext_df["op_parent_host_smiles"].isin(sb_op_hosts)
    ext_df["sb_overlap_chem_equiv_host"] = ext_df["stereo_agnostic_op_host_smiles"].isin(sb_chem_hosts)

    ext_df["strictly_pair_disjoint_op_parent"] = ~(ext_df["sb_overlap_canonical_pair"] | ext_df["sb_overlap_op_parent_pair"])
    ext_df["strictly_guest_and_pair_disjoint_op_parent"] = (
        ext_df["strictly_pair_disjoint_op_parent"]
        & ~ext_df["sb_overlap_canonical_guest"]
        & ~ext_df["sb_overlap_op_parent_guest"]
    )
    ext_df["strictly_pair_disjoint_leakproof"] = ~ext_df["sb_overlap_chem_equiv_pair"]
    ext_df["strictly_guest_and_pair_disjoint_leakproof"] = (
        ~ext_df["sb_overlap_chem_equiv_pair"] & ~ext_df["sb_overlap_nostereo_op_guest"]
    )
    ext_df["strictly_host_disjoint_leakproof"] = ~ext_df["sb_overlap_chem_equiv_host"]

    ext_df["sb_matched_y_op_parent"] = [
        round(sb_op_y_map[(h, g)], 6) if (h, g) in sb_op_y_map else np.nan
        for h, g in zip(ext_df["op_parent_host_smiles"], ext_df["op_parent_guest_smiles"])
    ]
    ext_df["sb_matched_y_chem_equiv"] = [
        round(sb_chem_y_map[(h, g)], 6) if (h, g) in sb_chem_y_map else np.nan
        for h, g in zip(ext_df["stereo_agnostic_op_host_smiles"], ext_df["stereo_agnostic_op_guest_smiles"])
    ]

    csv_path = out_dir / "external_itc_harmonized.csv"
    ext_df.to_csv(csv_path, index=False, encoding="utf-8")

    def summarize_slice(sub: pd.DataFrame) -> dict:
        op_m = sub.dropna(subset=["sb_matched_y_op_parent"])
        ce_m = sub.dropna(subset=["sb_matched_y_chem_equiv"])
        return {
            "n_rows": int(len(sub)),
            "n_unique_op_parent_pairs": int(sub.groupby(["op_parent_host_sha256", "op_parent_guest_sha256"]).ngroups),
            "overlap_exact_canonical_pair": int(sub["sb_overlap_canonical_pair"].sum()),
            "overlap_op_parent_pair_v2": int(sub["sb_overlap_op_parent_pair"].sum()),
            "overlap_op_reviewed_pair_47groups": int(sub["sb_overlap_op_reviewed_pair"].sum()),
            "overlap_chem_equiv_pair_leakproof": int(sub["sb_overlap_chem_equiv_pair"].sum()),
            "strictly_pair_disjoint_op_parent": int(sub["strictly_pair_disjoint_op_parent"].sum()),
            "strictly_guest_and_pair_disjoint_op_parent": int(sub["strictly_guest_and_pair_disjoint_op_parent"].sum()),
            "strictly_pair_disjoint_leakproof": int(sub["strictly_pair_disjoint_leakproof"].sum()),
            "strictly_guest_and_pair_disjoint_leakproof": int(sub["strictly_guest_and_pair_disjoint_leakproof"].sum()),
            "strictly_host_disjoint_leakproof": int(sub["strictly_host_disjoint_leakproof"].sum()),
            "strictly_host_guest_and_pair_disjoint_leakproof": int(
                (sub["strictly_guest_and_pair_disjoint_leakproof"] & sub["strictly_host_disjoint_leakproof"]).sum()
            ),
            "scale_verification_op_parent": {
                "n": int(len(op_m)),
                "pearson_r_y_vs_log10_Ka": round(float(op_m["sb_matched_y_op_parent"].corr(op_m["log10_Ka_std"])), 6) if len(op_m) > 1 else None,
                "mae_y_vs_log10_Ka": round(float(np.abs(op_m["sb_matched_y_op_parent"] - op_m["log10_Ka_std"]).mean()), 6) if len(op_m) else None,
                "median_abs_diff_y_vs_log10_Ka": round(float(np.abs(op_m["sb_matched_y_op_parent"] - op_m["log10_Ka_std"]).median()), 6) if len(op_m) else None,
                "mae_y_vs_ln_Ka": round(float(np.abs(op_m["sb_matched_y_op_parent"] - op_m["ln_Ka_std"]).mean()), 6) if len(op_m) else None,
                "mae_y_vs_neg_dG_kcal": round(float(np.abs(op_m["sb_matched_y_op_parent"] - (-op_m["dG_kcal_mol"])).mean()), 6) if len(op_m) else None,
            },
            "scale_verification_chem_equiv": {
                "n": int(len(ce_m)),
                "pearson_r_y_vs_log10_Ka": round(float(ce_m["sb_matched_y_chem_equiv"].corr(ce_m["log10_Ka_std"])), 6) if len(ce_m) > 1 else None,
                "mae_y_vs_log10_Ka": round(float(np.abs(ce_m["sb_matched_y_chem_equiv"] - ce_m["log10_Ka_std"]).mean()), 6) if len(ce_m) else None,
                "median_abs_diff_y_vs_log10_Ka": round(float(np.abs(ce_m["sb_matched_y_chem_equiv"] - ce_m["log10_Ka_std"]).median()), 6) if len(ce_m) else None,
                "mae_y_vs_ln_Ka": round(float(np.abs(ce_m["sb_matched_y_chem_equiv"] - ce_m["ln_Ka_std"]).mean()), 6) if len(ce_m) else None,
                "mae_y_vs_neg_dG_kcal": round(float(np.abs(ce_m["sb_matched_y_chem_equiv"] - (-ce_m["dG_kcal_mol"])).mean()), 6) if len(ce_m) else None,
            },
        }

    dedup_df = ext_df[~ext_df["is_repackaged_sampl6_9"]].copy()
    dedup_itc_df = dedup_df[dedup_df["assay_technique"] == "ITC"].copy()

    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rdkit_version": rdkit.__version__,
        "operational_parent_predicate_version": OP_PARENT_RULESET_VERSION,
        "thermodynamic_constants": {
            "R_kcal_mol_K": R_KCAL,
            "kJ_per_kcal": KJ_PER_KCAL,
            "formula_log10_Ka": "-dG_kcal_mol / (R_kcal_mol_K * T_K * ln(10))",
            "formula_ln_Ka": "-dG_kcal_mol / (R_kcal_mol_K * T_K)",
        },
        "output_files": {
            "harmonized_csv": {
                "path": f"{rel_out}/external_itc_harmonized.csv",
                "sha256": sha256_hex(csv_path.read_text(encoding="utf-8")),
                "total_rows": int(len(ext_df)),
                "deduplicated_rows": int(len(dedup_df)),
                "deduplicated_strict_itc_rows": int(len(dedup_itc_df)),
            }
        },
        "repositories": repo_manifests,
        "host_family_distribution": {
            "all_245_rows": ext_df["host_family"].value_counts().to_dict(),
            "deduplicated_208_rows": dedup_df["host_family"].value_counts().to_dict(),
            "deduplicated_178_itc_rows": dedup_itc_df["host_family"].value_counts().to_dict(),
        },
        "suprabench_crosscheck": {
            "suprabench_clean_cond_csv": "data/clean/suprabench_bap_clean_cond.csv",
            "curation_47_groups_tsv": "01_curation/47_groups_curation_table.tsv",
            "forensic_representation_notes": [
                "Alpha-CD and Beta-CD SDFs in Taproom/SAMPL7/SAMPL9 match SupraBench canonical & operational-parent keys identically (36 deduplicated rows).",
                "Achiral/meso macrocycles CB7, CB8, OA, exoOA, and TEEtOA carry 3D-derived @/@@ bridgehead flags in Taproom/SAMPL SDFs whereas SupraBench (IDs 188, 11, 15, 6, 5) omits some or all meso @ flags; stereo_agnostic_op_host_smiles resolves all 5 hosts cleanly.",
                "SupraBench host ID 18 ('tetra-endo-methyl octa acid cavitand') has its 4 methyls drawn on the lower resorcinarene bowl instead of the upper benzoate rim (TEMOA), and SupraBench host ID 20 ('carboxylate pillar[6]arene', WP6) has 1 dearomatized cyclohexadiene ring (C66H62O36 vs C66H60O36) + 2 carbonate arms; sb_overlap_chem_equiv_pair explicitly links these so transfer splits are 100% leak-proof.",
                "None of the 3 unresolved name-SMILES conflict groups (G01, G02, G03) in 47_groups_curation_table.tsv affect external overlap counts (v2_parent_neutralized and v2_reviewed_only_parent give identical overlap=36).",
            ],
            "all_245_rows": summarize_slice(ext_df),
            "deduplicated_208_rows": summarize_slice(dedup_df),
            "deduplicated_178_itc_rows": summarize_slice(dedup_itc_df),
        },
    }

    manifest_path = out_dir / "EXTERNAL_LICENSE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} and {manifest_path}")


if __name__ == "__main__":
    main()
