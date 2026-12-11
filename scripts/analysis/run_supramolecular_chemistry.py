import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import sys

sys.dont_write_bytecode = True

import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import time
import warnings
from functools import lru_cache
from io import BytesIO
from itertools import combinations
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse, stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_3d_complementarity as p2
import run_conformal_and_calibration as p3


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
OUT = ROOT / "results"
REV = Path(__file__).resolve().parents[2]
SCRUB = p2.SCRUB_ROOT
JOBS = 8
INNER_K = 4
SEEDS = [0, 1, 2, 3, 4]
BOOT_SEED = 20261205
BOOT_DRAWS = 3000
KCAL_PER_LOG10 = 1.364247
RT = 0.592
CONFORMER_SEED = 20261207
NOT_APPLICABLE = "not_applicable"
UNDEFINED = "undefined"
AUDIT_GEOMETRY = "c3_macrocycle_open_pore_audit.csv"
OPEN_MODEL = "3D_OpenPore_FullComp_RF"
SDF_MODEL = "3D_DepositedSDF_FullComp_RF"
FULL = "full_suprabench_2383"
NO_CD = "suprabench_no_cyclodextrin_2031"
NO_CB = "suprabench_no_cucurbituril_1650"
NO_CAV = "suprabench_no_cavitand_2304"
NO_WP = "suprabench_no_pillararene_2326"
GEOMETRY_FIELDS = (
    "mol_volume_A3", "ring_mean_pore_A", "axis_free_diameter_A",
    "axis_signed_diameter_A", "near_axis_max_free_diameter_A", "ring_plane_rms_A",
    "ring_atom_count", "ring_axial_vdw_length_A", "open_cavity_cylinder_A3",
)
SHAPE_FIELDS = (
    "vol_3d", "labute_asa", "rg_3d", "L1_3d", "L2_3d", "L3_3d", "asphericity_3d",
    "spherocity_3d", "npr1_3d", "npr2_3d", "dipole_3d",
)
PUBLISHED = {
    "alpha-CD": (4.7, 5.3, "rim-diameter range", "https://doi.org/10.1021/cr9700181"),
    "beta-CD": (6.0, 6.5, "rim-diameter range", "https://doi.org/10.1021/cr9700181"),
    "gamma-CD": (7.5, 8.3, "rim-diameter range", "https://doi.org/10.1021/cr9700181"),
    "CB[6]": (3.9, 3.9, "portal diameter", "https://doi.org/10.1039/C4CS00273C"),
    "CB[7]": (5.4, 5.4, "portal diameter", "https://doi.org/10.1039/C4CS00273C"),
    "CB[8]": (6.9, 6.9, "portal diameter", "https://doi.org/10.1039/C4CS00273C"),
}


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def write_csv(name, rows):
    """Only the explicitly supplied deliverable paths are ever opened for writing."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = OUT / name
    pending = path.with_suffix(".csv.tmp")
    frame.replace("", NOT_APPLICABLE).to_csv(
        pending, index=False, encoding="utf-8", na_rep=NOT_APPLICABLE,
    )
    pending.replace(path)
    log(f"Wrote {name} ({len(frame):,} records)")
    return frame


@lru_cache(maxsize=None)
def active_smiles(raw):
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError(f"Unparseable archived SMILES: {raw}")
    frags = p2.select_active_fragments(mol)
    return ".".join(sorted(Chem.MolToSmiles(f, isomericSmiles=True) for f in frags))


def host_label(name):
    return {
        "α-cyclodextrin": "alpha-CD", "alpha-cyclodextrin": "alpha-CD",
        "β-cyclodextrin": "beta-CD", "beta-cyclodextrin": "beta-CD",
        "γ-cyclodextrin": "gamma-CD", "gamma-cyclodextrin": "gamma-CD",
        "cucurbit[6]uril": "CB[6]", "cucurbit[7]uril": "CB[7]",
        "cucurbit[8]uril": "CB[8]", "cucurbit[8]uril (cb8)": "CB[8]",
        "octa-acid (oa)": "OA", "octa-acid (oah)": "OA",
        "tetra-endo-methyl octa-acid (temoa)": "TEMOA",
        "tetra-endo-methyl octa-acid (temoa/oame)": "TEMOA",
        "carboxylated pillar[6]arene (wp6)": "WP6",
    }.get(name.casefold(), name)


def load_external():
    # Keep the 208-row index used by the frozen prediction arrays. ITC is a mask on it.
    ext = pd.read_csv(INPUT / "external_itc_harmonized.csv")
    ext = ext.loc[~ext.is_repackaged_sampl6_9.astype(bool)].reset_index(drop=True)
    if len(ext) != 208 or ext.assay_technique.eq("ITC").sum() != 178:
        raise ValueError("External frozen row order or assay coverage changed")
    return ext


def load_ledger():
    return pd.read_parquet(OUT / "mol3d_conformer_ledger.parquet").set_index("raw_smiles")


def embed_conformers(frag, count, seed, threads, use_small_rings):
    mh = Chem.AddHs(frag)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useMacrocycleTorsions = True
    params.useSmallRingTorsions = use_small_rings
    params.numThreads = threads
    params.useRandomCoords = False
    params.maxIterations = 200
    ids = list(AllChem.EmbedMultipleConfs(mh, numConfs=count, params=params))
    first = len(ids)
    if first < min(5, count):
        params.useRandomCoords = True
        params.clearConfs = False
        params.randomSeed = seed + 1
        ids += list(AllChem.EmbedMultipleConfs(mh, numConfs=count - first, params=params))
    if not ids:
        return mh, first, "none", []
    if mh.GetNumAtoms() == 1:
        return mh, first, "single_atom_no_internal_energy", [(cid, 0, 0.0) for cid in ids]
    if AllChem.MMFFHasAllMoleculeParams(mh):
        field = "MMFF94s"
        parameters = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant=field)

        def force_field(cid):
            return AllChem.MMFFGetMoleculeForceField(mh, parameters, confId=cid)

    elif AllChem.UFFHasAllMoleculeParams(mh):
        field = "UFF"

        def force_field(cid):
            return AllChem.UFFGetMoleculeForceField(mh, confId=cid)

    else:
        return mh, first, "unparameterized", [(cid, -1, math.nan) for cid in ids]
    # A linear-search failure applies to one pose. Keep its failure status and
    # exclude its energy from selection and Boltzmann weighting.
    values = []
    for cid in ids:
        try:
            ff = force_field(cid)
            if ff is None:
                values.append((cid, -1, math.nan))
                continue
            flag = ff.Minimize(maxIts=250)
            values.append((cid, int(flag), float(ff.CalcEnergy())))
        except (RuntimeError, ValueError):
            values.append((cid, -2, math.nan))
    return mh, first, field, values


def embed_open_pore_macrocycle_ensemble(frag, M=20, seed=CONFORMER_SEED):
    return embed_conformers(frag, M, seed, threads=4, use_small_rings=True)


def vdw_radii(mol):
    table = Chem.GetPeriodicTable()
    return np.array([table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()])


def gasteiger(mol):
    AllChem.ComputeGasteigerCharges(mol)
    return np.array([float(atom.GetProp("_GasteigerCharge")) for atom in mol.GetAtoms()])


def conformer_shape(mol, cid, radii, charges, volume=None):
    pos = mol.GetConformer(cid).GetPositions()
    centered = pos - pos.mean(axis=0)
    if len(pos) == 1:
        extents = [2 * radii[0]] * 3
        shape = [math.sqrt(0.6) * radii[0], 0.0, 1.0, 1.0, 1.0]
    else:
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ axes.T
        proj = np.pad(proj, ((0, 0), (0, 3 - proj.shape[1])))
        extents = np.sort((proj + radii[:, None]).max(axis=0) - (proj - radii[:, None]).min(axis=0))[::-1]
        shape = [fn(mol, confId=cid) for fn in (
            Descriptors3D.RadiusOfGyration, Descriptors3D.Asphericity,
            Descriptors3D.SpherocityIndex, Descriptors3D.NPR1, Descriptors3D.NPR2,
        )]
    vals = [float(AllChem.ComputeMolVolume(mol, cid, gridSpacing=0.2)) if volume is None else volume,
            rdMolDescriptors.CalcLabuteASA(mol), shape[0], *extents, *shape[1:],
            np.linalg.norm(charges @ centered)]
    return dict(zip(SHAPE_FIELDS, map(float, vals), strict=True))


def macrocycle_geometry(mol, cid, ring, radii):
    geom = p2.measure_macrocycle(mol, cid)
    pos = mol.GetConformer(cid).GetPositions()[ring]
    _, _, axes = np.linalg.svd(pos - pos.mean(axis=0), full_matrices=False)
    axial = pos @ axes[2]
    length = float((axial + radii[ring]).max() - (axial - radii[ring]).min())
    geom["ring_axial_vdw_length_A"] = length
    geom["open_cavity_cylinder_A3"] = float(math.pi / 4 * geom["near_axis_max_free_diameter_A"]**2 * length)
    return geom


def boltzmann_weights(energy):
    energy = np.asarray(energy, dtype=float)
    weights = np.exp(-(energy - energy.min()) / RT)
    return weights / weights.sum()


def weighted_record(records, weights, fields):
    return {k: float(weights @ np.array([r[k] for r in records])) for k in fields}


def host_ensemble(task):
    smi, names, families = task
    frag = Chem.MolFromSmiles(smi)
    rings = p2.macrocycle_candidates(frag)
    if len(Chem.GetMolFrags(frag)) != 1:
        return [{"record_type": "host", "active_smiles": smi, "host": names, "family": families,
                 "regime": "Ensemble20_OpenPore_LowEnergy", "status": "multi_active_fragments",
                 "n_requested": 20, "n_embedded": 0}]
    ring = max(rings, key=len)
    mh, first, field, conformers = embed_open_pore_macrocycle_ensemble(frag)
    common = {"active_smiles": smi, "host": names, "family": families, "n_requested": 20,
              "n_embedded": len(conformers), "n_distance_geometry": first, "force_field": field}
    if not conformers:
        return [{**common, "record_type": "host", "regime": "Ensemble20_OpenPore_LowEnergy",
                 "status": "embedding_failed"}]
    radii, charges = vdw_radii(mh), gasteiger(mh)
    records = []
    for cid, flag, energy in conformers:
        geom = macrocycle_geometry(mh, cid, ring, radii)
        records.append({"conformer_id": cid, "embed_strategy": "distance_geometry" if cid < first else "random_coords",
                        "ff_status": flag, "E_kcal_mol": energy, **geom,
                        **conformer_shape(mh, cid, radii, charges, geom["mol_volume_A3"])})
    rows = [{**common, **r, "record_type": "host_conformer", "regime": "Ensemble20",
             "status": "measured"} for r in records]
    energy_pool = [r for r in records if np.isfinite(r["E_kcal_mol"])]
    open_pool = [r for r in energy_pool if r["near_axis_max_free_diameter_A"] > 2.0]
    if open_pool:
        chosen = min(open_pool, key=lambda r: (r["E_kcal_mol"], r["conformer_id"]))
        why = "open_gt_2A_min_energy"
    else:
        chosen = max(records, key=lambda r: (r["near_axis_max_free_diameter_A"], -r["conformer_id"]))
        why = "max_clearance_fallback"
    rows.append({**common, **chosen, "record_type": "host", "regime": "Ensemble20_OpenPore_LowEnergy",
                 "status": why, "n_open_gt_2A": sum(r["near_axis_max_free_diameter_A"] > 2 for r in records)})
    if energy_pool:
        lowest = min(energy_pool, key=lambda r: (r["E_kcal_mol"], r["conformer_id"]))
        weights = boltzmann_weights([r["E_kcal_mol"] for r in energy_pool])
        mean = weighted_record(energy_pool, weights, (*GEOMETRY_FIELDS, *SHAPE_FIELDS, "E_kcal_mol"))
        rows.extend({**common, **row, "record_type": "host", "regime": regime, "status": "measured"}
                    for regime, row in [("Ensemble20_LowestEnergy", lowest), ("Ensemble20_Boltzmann_298K", mean)])
    else:
        rows.extend({**common, "record_type": "host", "regime": regime, "status": "force_field_unavailable"}
                    for regime in ("Ensemble20_LowestEnergy", "Ensemble20_Boltzmann_298K"))
    return rows


def guest_ensemble(smi):
    mol = Chem.MolFromSmiles(smi)
    count = 5
    common = {"record_type": "guest", "regime": "GuestEnsemble5_Boltzmann_298K",
              "active_smiles": smi, "n_requested": count}
    if len(Chem.GetMolFrags(mol)) != 1:
        return {**common, "status": "singleconf_fragment_assembly_retained", "n_embedded": 0}
    mh, first, field, confs = embed_conformers(mol, count, CONFORMER_SEED, threads=1, use_small_rings=True)
    common.update(n_embedded=len(confs), n_distance_geometry=first, force_field=field,
                  n_ff_failed=sum(flag < 0 for _, flag, _ in confs))
    usable = [(cid, energy) for cid, _, energy in confs if np.isfinite(energy)]
    if not usable:
        return {**common, "status": "geometry_or_energy_unavailable"}
    radii, charges = vdw_radii(mh), gasteiger(mh)
    records = [conformer_shape(mh, cid, radii, charges) for cid, _ in usable]
    weights = boltzmann_weights([energy for _, energy in usable])
    return {**common, "status": "measured", "n_ff_converged": sum(flag == 0 for _, flag, _ in confs),
            **weighted_record(records, weights, SHAPE_FIELDS)}


def geometry_inventory(cond, ext, ledger):
    itc = ext[ext.assay_technique.eq("ITC")]
    hosts = pd.concat([cond[["host_smiles", "host_name", "family"]],
                       itc[["host_smiles", "host_name", "host_family"]].rename(columns={"host_family": "family"})])
    hosts = hosts.drop_duplicates().assign(active_smiles=lambda d: d.host_smiles.map(active_smiles))
    hosts["host_label"] = hosts.host_name.map(host_label)
    hosts["macro_size"] = hosts.host_smiles.map(ledger.max_macrocycle_ring_size)
    hosts["n_heavy"] = hosts.host_smiles.map(ledger.n_heavy_active)
    guests = sorted({active_smiles(s) for s in pd.concat([cond.guest_smiles, itc.guest_smiles])})
    macro = hosts.loc[hosts.macro_size >= 12].groupby("active_smiles", sort=True)
    work = [(smi, " | ".join(sorted(set(group.host_label))), " | ".join(sorted(set(group.family))))
            for smi, group in macro]
    sizes = hosts.groupby("active_smiles").n_heavy.max()
    # Start the expensive macrocycles early so they can overlap with one smaller host.
    work.sort(key=lambda job: (-sizes.loc[job[0]], job[0]))
    return hosts, guests, work


def remote_geometry_cache():
    """Geometry checkpoints and upstream raw SDF deposits reside in the archival cache directory."""
    cache = Path(os.environ.get("SUPRABENCH_GEOMETRY_CACHE", "runs/geometry_cache"))
    if os.name == "nt" or not cache.resolve().is_relative_to(Path("/content")):
        raise RuntimeError("C3 geometry is cloud-only; its cache must be under /content")
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def geometry_checkpoint(rows, signature, cache):
    target = cache / "ensemble_checkpoint.json"
    temp = target.with_suffix(".tmp")
    # Missing force-field energies are explicit nulls in this private checkpoint.
    clean = [{k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
              for k, v in row.items()} for row in rows]
    temp.write_text(json.dumps({"signature": signature, "rows": clean}, allow_nan=False), encoding="utf-8")
    temp.replace(target)


def run_geometry():
    cache = remote_geometry_cache()
    cond = pd.read_csv(INPUT / "suprabench_bap_clean_cond.csv")
    ext = load_external()
    ledger = load_ledger()
    hosts, guests, work = geometry_inventory(cond, ext, ledger)
    source = Path(__file__).read_text(encoding="utf-8")
    protocol = source[source.index("def embed_conformers("):source.index("def geometry_inventory(")]
    signature = hashlib.sha256(json.dumps(
        [CONFORMER_SEED, RT, 20, 5, guests, sorted(work), protocol],
        ensure_ascii=True, sort_keys=True,
    ).encode("utf-8")).hexdigest()
    rows = []
    checkpoint = cache / "ensemble_checkpoint.json"
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            rows = previous["rows"]
        else:
            log("C3 geometry checkpoint protocol/inventory changed; generating a fresh cloud checkpoint")
    done_hosts = {r["active_smiles"] for r in rows if r["regime"] == "Ensemble20_OpenPore_LowEnergy"}
    done_guests = {r["active_smiles"] for r in rows if r["record_type"] == "guest"}
    log(f"C3 geometry started. {len(work)} macrocycle and {len(guests)} guest graphs. "
        f"Resuming {len(done_hosts)} hosts and {len(done_guests)} guests.")
    with futures.ThreadPoolExecutor(max_workers=JOBS) as pool:
        jobs = {pool.submit(guest_ensemble, s): s for s in guests if s not in done_guests}
        for i, job in enumerate(futures.as_completed(jobs), 1):
            try:
                row = job.result()
            except RuntimeError as error:
                reason = " ".join(str(error).split())
                row = {"record_type": "guest", "regime": "GuestEnsemble5_Boltzmann_298K",
                       "active_smiles": jobs[job], "n_requested": 5,
                       "status": "geometry_runtime_error", "geometry_error": reason}
                log(f"C3 guest geometry unavailable ({i}/{len(jobs)}): {reason}")
            except Exception:
                for pending in jobs:
                    pending.cancel()
                raise
            rows.append(row)
            if i == 10 or i % 50 == 0:
                log(f"C3 guest ensembles {i}/{len(jobs)}")
                geometry_checkpoint(rows, signature, cache)
    geometry_checkpoint(rows, signature, cache)
    write_csv(AUDIT_GEOMETRY, rows)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(host_ensemble, job): job for job in work if job[0] not in done_hosts}
        for i, job in enumerate(futures.as_completed(jobs), 1):
            try:
                result = job.result()
            except RuntimeError as error:
                smi, names, families = jobs[job]
                reason = " ".join(str(error).split())
                result = [{"record_type": "host", "active_smiles": smi, "host": names, "family": families,
                           "regime": "Ensemble20_OpenPore_LowEnergy", "n_requested": 20,
                           "n_embedded": UNDEFINED, "status": "geometry_runtime_error", "geometry_error": reason}]
            except Exception:
                for pending in jobs:
                    pending.cancel()
                raise
            rows.extend(result)
            selected = next(r for r in result if r["regime"] == "Ensemble20_OpenPore_LowEnergy")
            log(f"C3 host ensembles {i}/{len(jobs)}. {jobs[job][1]} ({selected['n_embedded']}/20)")
            if i % 8 == 0:
                geometry_checkpoint(rows, signature, cache)
                write_csv(AUDIT_GEOMETRY, rows)
    geometry_checkpoint(rows, signature, cache)
    for row in rows:
        row["geometry_protocol_sha256"] = signature
    write_csv(AUDIT_GEOMETRY, rows)
    return rows


FORMULA_MODELS = {
    "FM2026_GuestFormula_Ridge": "guest_formula",
    "FM2026_GuestFormula_RF": "guest_formula",
    "FM2026_HostGuestFormula_RF": "pair_formula",
}
CHIRAL_MODELS = {
    "ECFP_Achiral_RF": "ecfp_achiral",
    "ECFP_Chiral_RF": "ecfp_chiral",
    "PAIR32D_plus_ECFP_Achiral_RF": "pair_ecfp_achiral",
    "PAIR32D_plus_ECFP_Chiral_RF": "pair_ecfp_chiral",
}
RF_GRID = p2.get_hpo_grids()["PAIR_RF"]
RIDGE_GRID = [{"alpha": float(a)} for a in np.logspace(-4, 4, 12)]
FM_FEATURES = (
    "n_C", "n_H", "n_N", "n_O", "n_S", "n_P", "n_Hal", "n_heavy_formula",
    "formal_charge", "abs_formal_charge", "dbe_unsaturation", "c_to_heavy_ratio",
)
MAJOR_FAMILIES = ["cucurbituril", "cyclodextrin", "calixarene", "pillararene", "cavitand", "other"]
INTERNAL_COUNTS = {"row_random": 2383, "host_cold": 2383, "guest_cold": 2383, "double_cold": 1716,
                   "family_cold": 2383}
OUT_NAMES = {
    "c1": "c1_franks_masson_internal.csv",
    "c1_external": "c1_franks_masson_external.csv",
    "shap": "c1_treeshap_kcal_by_family.csv",
    "chirality": "c2_chirality_pairs_and_models.csv",
    "c2": "c2_chirality_cold_eval.csv",
    "medium": "c2_protonation_and_medium_strata.csv",
    "geometry": AUDIT_GEOMETRY,
    "c3": "c3_open_pore_3d_internal.csv",
    "c3_external": "c3_open_pore_3d_external.csv",
    "c3_boot": "c3_open_pore_paired_bootstrap.csv",
    "c4": "c4_maximin_chemical_mechanism.csv",
    "kit": "c4_catalog_10reagent_panel.csv",
    "domain": "c4_applicability_domain_physics.csv",
    "leakage": "chemistry_leakage_audit.json",
    "report": "SUPRAMOLECULAR_CHEMISTRY_SUMMARY.md",
}


def geometry_number(record, key):
    try:
        return float(record.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def deposited_sdf_sources(ext, cache):
    """Pinned sources; optional SAMPL host files are discovered, never guessed."""
    tap = "https://raw.githubusercontent.com/slochower/host-guest-benchmarks/06fe6e8ff316e2574f66dd8c849fda29c6868ca2/taproom/systems"
    sources = [(f"OpenFF_Taproom/{code}", f"{tap}/{code}/{code}.sdf")
               for code in ("acd", "bcd", "cb7", "cb8", "oah", "oam")]
    sources += [
        ("SAMPL6/CB8", "https://raw.githubusercontent.com/samplchallenges/SAMPL6/c661d3985af7fa0ba8c64a1774cfb2363cd31bda/host_guest/CB8AndGuests/CB8.sdf"),
        ("SAMPL7/bCD", "https://raw.githubusercontent.com/samplchallenges/SAMPL7/56c855eb7b95c1aef968285c4f2e9fdc54352182/host_guest/cyclodextrin_derivatives/host_files/bCD.sdf"),
    ]
    audit = []
    aliases = {"acd", "bcd", "cb7", "cb8", "oa", "oah", "oam", "oame", "temoa",
               "teetoa", "exooa", "wp6", "clip", "trimertrip"}
    repos = ext[["repo_url", "commit_sha"]].drop_duplicates().sort_values(["repo_url", "commit_sha"])
    for repo, sha in repos.itertuples(index=False, name=None):
        if not str(repo).startswith("https://github.com/samplchallenges/"):
            continue
        project = str(repo).removeprefix("https://github.com/")
        api = f"https://api.github.com/repos/{project}/git/trees/{sha}?recursive=1"
        target = cache / (hashlib.sha256(api.encode()).hexdigest() + ".tree.json")
        try:
            if target.is_file():
                raw = target.read_bytes()
            else:
                with urlopen(api, timeout=30) as response:
                    raw = response.read(16 * 1024 * 1024 + 1)
                if len(raw) > 16 * 1024 * 1024:
                    raise ValueError("Repository tree exceeds the bounded download size")
                json.loads(raw)
                target.write_bytes(raw)
            tree = json.loads(raw)
            if "tree" not in tree:
                raise ValueError("Repository tree response lacks entries")
            audit.append({"record_type": "deposited_discovery", "regime": "DepositedSDF",
                          "source": project, "source_url": api,
                          "status": "pinned_tree_truncated" if tree.get("truncated") else "pinned_tree_available"})
            for item in sorted(tree["tree"], key=lambda x: x["path"]):
                path = item["path"]
                if not path.lower().endswith(".sdf"):
                    continue
                stem = "".join(c for c in Path(path).stem.casefold() if c.isalnum())
                host_stem = stem.removeprefix("host").removesuffix("host")
                if host_stem not in aliases and "/host_files/" not in "/" + path.lower():
                    continue
                sources.append((project + "/" + path,
                                f"https://raw.githubusercontent.com/{project}/{sha}/{path}"))
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            audit.append({"record_type": "deposited_discovery", "regime": "DepositedSDF",
                          "source": project, "source_url": api,
                          "status": "unavailable_" + type(exc).__name__})
    return list(dict.fromkeys(sources)), audit


def load_deposited_geometry(bench, hosts, cache):
    """Use deposited starting coordinates without relaxation or charge changes."""
    targets = {}
    for smi in sorted(set(hosts.active_smiles)):
        mol = Chem.MolFromSmiles(smi)
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        targets.setdefault(key, []).append((smi, mol))
    descriptors = {}
    sources, rows = deposited_sdf_sources(bench.ext, cache)
    sdf_cache = cache / "deposited_sdfs"
    sdf_cache.mkdir(exist_ok=True)
    for source, url in sources:
        common = {"record_type": "deposited_source", "regime": "DepositedSDF",
                  "source": source, "source_url": url,
                  "coordinate_kind": "deposited_starting_coordinates_unrelaxed"}
        path = sdf_cache / (hashlib.sha256(url.encode()).hexdigest() + ".sdf")
        try:
            if path.is_file():
                raw = path.read_bytes()
            else:
                with urlopen(url, timeout=30) as response:
                    raw = response.read(16 * 1024 * 1024 + 1)
                if len(raw) > 16 * 1024 * 1024:
                    raise ValueError("SDF exceeds the bounded download size")
                path.write_bytes(raw)
            common["source_sdf_sha256"] = hashlib.sha256(raw).hexdigest()
            ref = next(Chem.ForwardSDMolSupplier(BytesIO(raw), removeHs=False), None)
            if ref is None or not ref.GetNumConformers() or not ref.GetConformer().Is3D():
                rows.append({**common, "status": "invalid_or_non3d_SDF"})
                continue
            fragments = p2.select_active_fragments(Chem.RemoveHs(ref))
            if len(fragments) != 1:
                rows.append({**common, "status": "multiple_active_SDF_fragments"})
                continue
            ref_graph = fragments[0]
            key = Chem.MolToSmiles(ref_graph, isomericSmiles=False)
            candidates = targets.get(key, [])
            if not candidates:
                rows.append({**common, "status": "no_exact_connectivity_charge_match"})
                continue
            # Explicitly specified stereocentres must agree. Unspecified archive
            # stereochemistry is distinguished from exact isomeric identity.
            compatible = [(s, m) for s, m in candidates
                          if m.HasSubstructMatch(ref_graph, useChirality=True)
                          and ref_graph.HasSubstructMatch(m, useChirality=True)]
            if not compatible:
                rows.append({**common, "status": "conflicting_specified_stereochemistry"})
                continue
            mh = Chem.AddHs(ref_graph, addCoords=True)
            cid = mh.GetConformer().GetId()
            radii, charges = vdw_radii(mh), gasteiger(mh)
            shape = conformer_shape(mh, cid, radii, charges)
            rings = p2.macrocycle_candidates(ref_graph)
            geom = macrocycle_geometry(mh, cid, max(rings, key=len), radii) if rings else {}
            for smi, _ in compatible:
                exact = Chem.MolToSmiles(ref_graph, isomericSmiles=True) == smi
                record = {**common, **shape, **geom, "active_smiles": smi,
                          "pore_diam_3d": geom.get("ring_mean_pore_A", 0.0),
                          "status": "isomeric_identity_match" if exact else "compatible_stereo_encoding_differs"}
                record["selected_for_test_substitution"] = smi not in descriptors
                descriptors.setdefault(smi, record)
                rows.append(record)
        except (URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            rows.append({**common, "status": "unavailable_or_invalid_" + type(exc).__name__})
    return descriptors, rows


class GeometryState:
    """Raw molecular geometry and strict training-fold-only matrix construction."""
    def __init__(self, bench, rows=None, archived_audit=False):
        self.bench = bench
        self.rows = list(run_geometry() if rows is None else rows)
        self.signature = next((r["geometry_protocol_sha256"] for r in self.rows
                               if "geometry_protocol_sha256" in r), UNDEFINED)
        self.host_selected = {r["active_smiles"]: r for r in self.rows
                              if r.get("record_type") == "host"
                              and r.get("regime") == "Ensemble20_OpenPore_LowEnergy"}
        self.guest_selected = {r["active_smiles"]: r for r in self.rows if r.get("record_type") == "guest"}
        self.ledger = bench.ledger
        self.active_ledger = {}
        for raw, row in self.ledger.iterrows():
            self.active_ledger.setdefault(active_smiles(raw), row.to_dict())
        self.deposited = {}
        if not archived_audit:
            hosts, _, _ = geometry_inventory(bench.cond, bench.ext, bench.ledger)
            self.deposited, deposited_rows = load_deposited_geometry(bench, hosts, remote_geometry_cache())
            self.rows.extend(deposited_rows)
            self.add_baseline_audit(hosts)
        inside_h = [self.lookup_host(s) for s in bench.cond.host_smiles]
        inside_g = [self.lookup_guest(s) for s in bench.cond.guest_smiles]
        outside_h = [self.lookup_host(s) for s in bench.ext.host_smiles]
        outside_g = [self.lookup_guest(s) for s in bench.ext.guest_smiles]
        deposited_h = [self.lookup_host(s, deposited=True) for s in bench.ext.host_smiles]
        self.H, self.G, self.H_ext, self.G_ext, self.H_deposited = [
            np.array([[geometry_number(r, c) for c in p2.MOL3D_COLS] for r in records], dtype=np.float32)
            for records in (inside_h, inside_g, outside_h, outside_g, deposited_h)]
        self.host_cavity, self.host_cavity_ext, self.deposited_cavity = [
            np.array([geometry_number(r, "open_cavity_cylinder_A3") for r in records])
            for records in (inside_h, outside_h, deposited_h)]
        volume = p2.MOL3D_COLS.index("vol_3d")
        self.guest_volume, self.guest_volume_ext = self.G[:, volume], self.G_ext[:, volume]
        self.deposited_idx = np.array([i for i in bench.ordered_test
                                       if active_smiles(bench.ext.host_smiles.iloc[i]) in self.deposited], dtype=int)
        self.feature_names = p2.get_feature_names_by_kind(bench.schema["pair_descriptor_columns"])["full"] + [
            "open_cavity_cylinder_est_A3", "guest_to_ringband_cyl_vol_ratio_est", "abs_ringband_vol_ratio_minus_0_55",
            "cavity_geometry_missing", "cavity_geometry_closed", "packing_ratio_missing"]
        if archived_audit:
            return
        for row in self.rows:
            name = str(row.get("host", NOT_APPLICABLE))
            published = [PUBLISHED[x] for x in name.split(" | ") if x in PUBLISHED]
            if len(published) == 1:
                low, high, definition, url = published[0]
                row.update(published_diameter_low_A=low, published_diameter_high_A=high,
                           published_diameter_definition=definition, published_diameter_source=url)
            row["geometry_protocol_sha256"] = self.signature
        for code, group in bench.ext.loc[bench.ordered_test].groupby("host_code", sort=True):
            supported = np.intersect1d(group.index.to_numpy(), self.deposited_idx)
            self.rows.append({"record_type": "deposited_coverage", "regime": "DepositedSDF",
                              "host": host_label(group.host_name.iloc[0]), "host_code": code,
                              "n_itc_denominator": len(group), "n_itc_with_accepted_SDF": len(supported),
                              "status": "covered" if len(supported) == len(group) else "SDF_unavailable_or_identity_unverified"})
        write_csv(AUDIT_GEOMETRY, self.rows)
        log(f"C3 deposited accepted support: {len(self.deposited_idx)}/178 ITC complexes")

    def base_record(self, raw):
        if raw in self.ledger.index:
            return self.ledger.loc[raw].to_dict()
        return dict(self.active_ledger[active_smiles(raw)])

    def lookup_host(self, raw, deposited=False):
        record = self.base_record(raw)
        smi = active_smiles(raw)
        selected = self.deposited.get(smi) if deposited else self.host_selected.get(smi)
        record.update(open_cavity_cylinder_A3=math.nan, source="SingleConf_Vacuum")
        if selected is not None:
            record.update({c: geometry_number(selected, c) for c in SHAPE_FIELDS})
            record.update(pore_diam_3d=geometry_number(selected, "ring_mean_pore_A"),
                          open_cavity_cylinder_A3=geometry_number(selected, "open_cavity_cylinder_A3"),
                          near_axis_max_free_diameter_A=geometry_number(selected, "near_axis_max_free_diameter_A"),
                          status=selected["status"], source=selected.get("source", "Ensemble20_OpenPore_LowEnergy"))
            # Acyclic deposited hosts have no defined central macrocycle pore.
            if deposited and "ring_mean_pore_A" not in selected:
                record["pore_diam_3d"] = 0.0
        return record

    def lookup_guest(self, raw):
        record = self.base_record(raw)
        selected = self.guest_selected.get(active_smiles(raw))
        record["source"] = "SingleConf_Vacuum"
        if selected is not None:
            record["status"] = selected["status"]
            if selected["status"] != "singleconf_fragment_assembly_retained":
                record.update({c: geometry_number(selected, c) for c in SHAPE_FIELDS})
                record["source"] = "GuestEnsemble5_Boltzmann_298K"
        return record

    def add_baseline_audit(self, hosts):
        frozen = pd.read_csv(OUT / "comp3d_macrocycle_fidelity.csv")
        diagnostics = {active_smiles(r["host_smiles"]): r for r in frozen.to_dict("records")
                       if r["source"] == "SupraBench_ETKDGv3_replay"}
        for smi, group in hosts.loc[hosts.macro_size >= 12].groupby("active_smiles", sort=True):
            raw = group.host_smiles.iloc[0]
            record = self.base_record(raw)
            diagnostic = diagnostics.get(smi, {})
            self.rows.append({"record_type": "host_baseline", "regime": "SingleConf_Vacuum",
                              "host": " | ".join(sorted(set(group.host_label))),
                              "active_smiles": smi, "family": " | ".join(sorted(set(group.family))),
                              "status": "frozen_axis_diagnostic_available" if diagnostic else "frozen_shape_only_axis_unavailable",
                              **{c: geometry_number(record, c) for c in SHAPE_FIELDS},
                              "mol_volume_A3": geometry_number(record, "vol_3d"),
                              "ring_mean_pore_A": geometry_number(record, "pore_diam_3d"),
                              **{c: geometry_number(diagnostic, c) for c in GEOMETRY_FIELDS
                                 if c not in ("mol_volume_A3", "ring_mean_pore_A")}})

    def matrices(self, fit, evaluate, external=False, deposited=False):
        b = self.bench
        fit, evaluate = np.asarray(fit), np.asarray(evaluate)
        H_eval = (self.H_deposited if deposited else self.H_ext) if external else self.H
        G_eval = self.G_ext if external else self.G
        if deposited and (not external or not np.isin(evaluate, self.deposited_idx).all()):
            raise ValueError("Deposited substitution is restricted to identity-verified external ITC rows")
        _, h_first = np.unique(b.hi[fit], return_index=True)
        _, g_first = np.unique(b.gi[fit], return_index=True)
        support_h, support_g = self.H[fit[h_first]], self.G[fit[g_first]]
        Xfit, Xeval = p2.build_fold_locked_matrices(
            b.xpair[fit], self.H[fit], self.G[fit], support_h, support_g,
            (b.xpair_ext if external else b.xpair)[evaluate], H_eval[evaluate], G_eval[evaluate])["full"]
        c_eval = (self.deposited_cavity if deposited else self.host_cavity_ext) if external else self.host_cavity
        c_fit, c_test = self.host_cavity[fit], c_eval[evaluate]
        finite = self.host_cavity[fit[h_first]]
        finite = finite[np.isfinite(finite)]
        center = float(np.median(finite)) if len(finite) else 0.0
        g_offset = b.xpair.shape[1] + len(p2.MOL3D_COLS) + p2.MOL3D_COLS.index("vol_3d")

        def extra(cavity, matrix):
            valid = np.isfinite(cavity) & (cavity > 0)
            pc = np.full(len(cavity), np.nan)
            pc[valid] = matrix[valid, g_offset] / cavity[valid]
            return np.column_stack([np.where(np.isfinite(cavity), cavity, center), pc,
                                    np.abs(pc - 0.55), ~np.isfinite(cavity),
                                    np.isfinite(cavity) & (cavity <= 0), ~valid]).astype(np.float32)

        af, ae = extra(c_fit, Xfit), extra(c_test, Xeval)
        af, ae = impute_from_fit(af, ae, af)
        result = np.column_stack([Xfit, af]), np.column_stack([Xeval, ae])
        if any(x.shape[1] != len(self.feature_names) or not np.isfinite(x).all() for x in result):
            raise ValueError("C3 fold matrix feature schema or finiteness mismatch")
        return result


def frozen_open_pore_comparators(bench):
    columns = ["regime", "fold_id", "row_index", "seed", "model", "y_true", "y_pred", "max_pair_sim"]
    frames = [pd.read_parquet(OUT / f"comp3d_{part}_preds.parquet", columns=columns,
                              filters=[("model", "==", "3D_FullComp_RF")])
              for part in ("canonical", "family")]
    frames.append(pd.read_parquet(OUT / "proxy2d_preds.parquet", columns=columns))
    frames.append(frozen_prediction_rows(["PAIR_RF"]))
    data = pd.concat(frames, ignore_index=True)
    if data.duplicated(["fold_id", "row_index", "seed", "model"]).any():
        raise ValueError("Duplicate frozen C3 comparator prediction keys")
    return data, rows_to_folds(bench, data)


def open_pore_bootstrap_slice(bench, ids, y, pred, ref, weights, blocks=None):
    # Preserve Proto2's weighted SSE -> model -> seed reduction order.
    sqerr = np.column_stack([*((pred - y) ** 2), *((ref - y) ** 2)])

    def deltas(w, yt, errors, p, q):
        centered = yt - yt.mean()
        total = w.sum(axis=1)
        sst = w @ (centered ** 2) - (w @ centered) ** 2 / np.maximum(total, 1.0)
        sse = (w @ errors).reshape(len(w), 2, len(SEEDS))
        r2 = (sse[:, 1, :] - sse[:, 0, :]).mean(axis=1) / np.where(sst > 1e-12, sst, np.nan)
        mae = (w @ (np.abs(p - yt) - np.abs(q - yt)).T).mean(axis=1)
        return np.column_stack([r2, mae / np.where(total > 0, total, np.nan)])

    point = deltas(np.ones((1, len(y))), y, sqerr, pred, ref)[0]
    rows = [summarize_contrast(deltas(weights, y, sqerr, pred, ref), point,
                               y, ids, bench, "pooled", 1)]
    if blocks:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            draws = np.nanmean([deltas(weights[:, b], y[b], sqerr[b], pred[:, b], ref[:, b])
                                for b in blocks], axis=0)
            point = np.mean([deltas(np.ones((1, len(b))), y[b], sqerr[b], pred[:, b], ref[:, b])[0]
                             for b in blocks], axis=0)
        rows.append(summarize_contrast(draws, point, y, ids, bench, "equal_block", len(blocks)))
    return rows


def run_open_pore(bench):
    if not hasattr(bench, "geometry"):
        bench.geometry = GeometryState(bench)
    models = {OPEN_MODEL: "open"}
    rows, predictions = fit_internal(bench, models, OUT_NAMES["c3"], INTERNAL_COUNTS)
    frozen, references = frozen_open_pore_comparators(bench)
    predictions.update(references)
    comparators = ("3D_FullComp_RF", "2D_PackingElecProxy_RF", "PAIR_RF")
    for regime in INTERNAL_COUNTS:
        for model in (OPEN_MODEL, *comparators):
            ids, folds, pred = pooled(bench, predictions, model, regime)
            rows.append({"record_type": "pooled", "regime": regime, "model": model,
                         "prediction_source": "Chemistry_fold_locked" if model == OPEN_MODEL else "frozen_no_refit",
                         "n_unique_measurements": len(np.unique(ids)), **score(bench.y[ids], pred)})
            for family in sorted(set(bench.family[ids])):
                mask = bench.family[ids] == family
                rows.append({"record_type": "within_family", "regime": regime, "family": family, "model": model,
                             "n_unique_measurements": len(np.unique(ids[mask])),
                             **score(bench.y[ids[mask]], pred[:, mask])})
            if regime == "double_cold":
                block_scores = [score(bench.y[ids[folds == f]], pred[:, folds == f]) for f in np.unique(folds)]
                equal = {c: mean_defined([s[c] for s in block_scores])
                         for c in ("r2", "spearman", "mae_log10_Ka", "mae_kcal_mol",
                                   "rmse_log10_Ka", "rmse_kcal_mol",
                                   "bias_pred_minus_obs_log10_Ka", "bias_pred_minus_obs_kcal_mol")}
                rows.append({"record_type": "equal_block", "regime": regime, "model": model,
                             "n_eval": len(ids), "n_blocks": len(block_scores), **equal})
    for row in rows:
        row["geometry_protocol_sha256"] = bench.geometry.signature
        row["packing_definition"] = "guest_occupied_volume/near_axis_clearance_cylinder_estimate;not_measured_cavity"
    write_csv(OUT_NAMES["c3"], rows)

    bootstrap_rows = []
    rng = np.random.default_rng(BOOT_SEED)
    similarity = frozen.loc[frozen.model.eq("PAIR_RF") & frozen.seed.eq(0)].set_index(["fold_id", "row_index"]).max_pair_sim
    # This order and consumption of the marginal draws reproduce Proto2's Owen stream.
    for regime in ("host_cold", "guest_cold", "double_cold"):
        ids, folds, pred = pooled(bench, predictions, OPEN_MODEL, regime)
        strata = [(regime + "_all", np.ones(len(ids), dtype=bool))]
        if regime == "double_cold":
            sims = similarity.reindex(pd.MultiIndex.from_arrays([folds, ids])).to_numpy()
            if not np.isfinite(sims).all() or len(ids) != 1716 or (sims < 0.4).sum() != 220:
                raise ValueError("Frozen C3 double-cold support differs from 1716/220 test appearances")
            strata = [("double_cold_all_1716", np.ones(len(ids), dtype=bool)),
                      ("double_cold_low_sim_lt0.4_220", sims < 0.4)]
        for stratum, mask in strata:
            selected, yt, pp = ids[mask], bench.y[ids[mask]], pred[:, mask]
            weights = owen_weights(bench, selected, rng, consume_marginal_draws=True)
            blocks = ([np.flatnonzero(folds[mask] == f) for f in np.unique(folds[mask])]
                      if stratum == "double_cold_all_1716" else None)
            for comparator in comparators:
                _, _, ref = pooled(bench, predictions, comparator, regime)
                for contrast in open_pore_bootstrap_slice(bench, selected, yt, pp, ref[:, mask], weights, blocks):
                    bootstrap_rows.append({"regime": regime, "stratum": stratum, "model": OPEN_MODEL,
                                           "comparator": comparator, "delta_r2_positive_favors": OPEN_MODEL,
                                           "delta_mae_negative_favors": OPEN_MODEL, **contrast})
    write_csv(OUT_NAMES["c3_boot"], bootstrap_rows)

    external, ext_predictions = fit_external(
        bench, models, OUT_NAMES["c3_external"], deposited_idx=bench.geometry.deposited_idx)
    ext_frozen = pd.read_parquet(OUT / "comp3d_external_preds.parquet",
                                 filters=[("model", "in", list(comparators[:2]))])
    for (train, model), group in ext_frozen.groupby(["train_regime", "model"], sort=True):
        group = group.sort_values(["seed", "external_row_index"])
        if not np.array_equal(group.external_row_index, np.tile(np.arange(len(bench.ext)), len(SEEDS))):
            raise ValueError("Frozen external C3 comparator row alignment changed")
        if not np.array_equal(group.seed, np.repeat(SEEDS, len(bench.ext))):
            raise ValueError("Frozen external C3 comparator seed alignment changed")
        if not np.allclose(group.y_true, np.tile(bench.y_ext, len(SEEDS)), rtol=0, atol=5e-7):
            raise ValueError("Frozen external C3 comparator labels changed")
        ext_predictions[train, model] = group.y_pred.to_numpy().reshape(len(SEEDS), len(bench.ext))
    base = frozen_external_predictions(bench)
    ext_predictions.update({k: v for k, v in base.items() if k[1] == "PAIR_RF"})
    for cohort, train, idx in bench.cohorts:
        for model in comparators:
            if (train, model) not in ext_predictions:
                external.append({"record_type": "frozen_comparator_coverage", "external_cohort": cohort,
                                 "train_regime": train, "model": model,
                                 "cohort_denominator": len(idx), "n_eval": 0,
                                 "status": "no_frozen_prediction_for_this_train_regime"})
                continue
            external.append({"record_type": "cohort", "external_cohort": cohort,
                             "train_regime": train, "model": model, "prediction_source": "frozen_no_refit",
                             "cohort_denominator": len(idx), **score(bench.y_ext[idx], ext_predictions[train, model][:, idx])})
    for row in external:
        row["n_deposited_supported_itc_total"] = len(bench.geometry.deposited_idx)
        row["deposited_coordinates_are"] = "starting_coordinates;not_verified_crystallographic_or_solvated"
    write_csv(OUT_NAMES["c3_external"], external)
    return predictions, ext_predictions


def external_cohorts(ext):
    itc = ext.assay_technique.eq("ITC").to_numpy()
    pair = ext.strictly_pair_disjoint_leakproof.astype(bool).to_numpy()
    guest_pair = ext.strictly_guest_and_pair_disjoint_leakproof.astype(bool).to_numpy()
    host = ext.strictly_host_disjoint_leakproof.astype(bool).to_numpy()
    fam = ext.host_family.to_numpy()
    labels = ext.host_name.map(host_label).to_numpy()
    cohort_rows = [
        ("ext_itc_pair_disjoint_all_81", FULL, itc & pair, 81),
        ("ext_itc_guest_and_pair_disjoint_44", FULL, itc & guest_pair, 44),
        ("ext_itc_SAMPL7_9_unseen_modified_CDs_21", FULL, itc & host & (fam == "cyclodextrin"), 21),
        ("ext_itc_SAMPL7_TrimerTrip_clip_16", FULL, itc & ext.host_code.eq("clip").to_numpy(), 16),
        ("ext_ood_cyclodextrin_all_itc_71", NO_CD, itc & (fam == "cyclodextrin"), 71),
        ("ext_ood_cucurbituril_all_itc_48", NO_CB, itc & (fam == "cucurbituril"), 48),
        ("ext_itc_host_disjoint_all_37", FULL, itc & host, 37),
        ("ext_itc_all_178", FULL, itc, 178),
        ("ext_ood_cavitand_all_itc_46", NO_CAV, itc & (fam == "cavitand"), 46),
        ("ext_ood_cavitand_OA_TEMOA_itc", NO_CAV, itc & np.isin(labels, ["OA", "TEMOA"]), None),
        ("ext_ood_pillararene_WP6_itc_13", NO_WP, itc & (labels == "WP6"), 13),
        ("ext_itc_SAMPL9_WP6_pair_disjoint_10", FULL, itc & pair & (labels == "WP6"), 10),
    ]
    cohorts = []
    for name, train, mask, n in cohort_rows:
        idx = np.flatnonzero(mask)
        if n is not None and len(idx) != n:
            raise ValueError(f"External cohort {name} has {len(idx)} rows, expected {n}")
        cohorts.append((name, train, idx))
    return cohorts


@lru_cache(maxsize=None)
def formula_vector(smi):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    counts = np.bincount([a.GetAtomicNum() for a in mol.GetAtoms()], minlength=119)
    c, h, n, o, s, p = counts[[6, 1, 7, 8, 16, 15]]
    hal = sum(counts[[9, 17, 35, 53]])
    heavy = sum(counts[2:])
    charge = Chem.GetFormalCharge(mol)
    return np.array([c, h, n, o, s, p, hal, heavy, charge, abs(charge),
                     c + 1.0 - (h + hal - n) / 2.0, c / max(heavy, 1)], dtype=np.float64)


def stack_by_smiles(series, operation):
    return np.vstack([operation(active_smiles(s)) for s in series])


def external_conditions(ext):
    df = pd.DataFrame({"temp_C": ext.T_K_recorded - 273.15, "ph_val": ext.pH})
    text = ext.buffer.fillna("").str.strip().str.lower()
    df["solvent_bucket"] = np.select(
        [text.str.contains(r"phosphate|borate|boron|phosphat|\bpbs\b|op\[|op\(|b1\(", regex=True),
         text.str.contains(r"\bdmso\b|\bmethanol\b|\bacetonitrile\b", regex=True),
         text.str.contains(r"\bd2o\b.*\bh2o\b", regex=True),
         text.str.contains(r"\bd2o\b", regex=True),
         text.str.contains(r"\bwater\b|\bh2o\b", regex=True),
         text.eq("")],
        ["buffer", "other", "ambiguous_water_isotope", "D2O", "water", "missing"], default="complex",
    )
    return df


class Benchmark:
    def __init__(self):
        self.data = p3.load_internal_dataset(SCRUB)
        self.cond = self.data["cond"]
        self.y = self.data["y"]
        self.ch = self.data["ch"]
        self.cg = self.data["cg"]
        self.family = self.data["family"]
        self.xpair = self.data["X_pair"]
        self.hi = self.data["host_index"]
        self.gi = self.data["guest_index"]
        self.splits = p3.build_outer_splits(self.data, SCRUB)
        self.by_fold = {s["fold_id"]: s for s in self.splits}
        self.tab_path = SCRUB / "data/canonical_cpu/features/tabular_features.npz"
        self.schema = json.loads((self.tab_path.parent / "feature_schema.json").read_text(encoding="utf-8"))["feature_schema"]
        with np.load(self.tab_path) as z:
            self.host_smiles = z["unique_host_smiles"].tolist()
            self.guest_smiles = z["unique_guest_smiles"].tolist()
            self.conditions = z["X_condition"]
        self.ledger = load_ledger()
        _, comp3d_splits = p2.load_suprabench_and_splits(self.ledger.reset_index())
        for a, b in zip(self.splits, comp3d_splits, strict=True):
            if a["fold_id"] != b["fold_id"] or any(not np.array_equal(a[k], b[k]) for k in ("train", "test")):
                raise ValueError(f"Proto2/3 fold mismatch at {a['fold_id']}")
        for regime, expected in INTERNAL_COUNTS.items():
            actual = sum(len(s["test"]) for s in self.splits if s["regime"] == regime)
            if actual != expected:
                raise ValueError(f"{regime} test appearances {actual} != {expected}")
        assert len(self.splits) == 35 and len(self.cond) == 2383
        for split in self.splits:
            self.inner(split["regime"], split["train"])
        self.ext = load_external()
        self.ext_cond = external_conditions(self.ext)
        self.y_ext = self.ext.log10_Ka_std.to_numpy(dtype=float)
        self.xpair_ext = p2.build_2d_pair_features_from_smiles(
            self.ext.host_smiles.tolist(), self.ext.guest_smiles.tolist(),
        )
        self.cohorts = external_cohorts(self.ext)
        self.train_sets = {FULL: np.arange(len(self.y))}
        for label, excluded in ((NO_CD, "cyclodextrin"), (NO_CB, "cucurbituril"),
                                (NO_CAV, "cavitand"), (NO_WP, "pillararene")):
            self.train_sets[label] = self.by_fold[f"family_cold/{excluded}"]["train"]
            assert len(self.train_sets[label]) == int(label.rsplit("_", 1)[1])
        self.features = {}
        self.ordered_test = self.ext.index[self.ext.assay_technique.eq("ITC")].to_numpy()
        self.rf = {}

    def inner(self, regime, fit_rows):
        proto2 = p2.build_task_matched_inner_splits(regime, fit_rows, self.ch, self.cg, K=INNER_K)
        # Fresh fits follow Proto2's matched row-random design. The frozen
        # Proto3 run dispatches its own row-random outer folds to host grouping.
        kind = "row_random" if regime == "row_random" else p3.task_matched_kind(regime)
        proto3 = p3.build_inner_splits_by_kind(kind, fit_rows, self.ch, self.cg, INNER_K)
        for a, b in zip(proto2, proto3, strict=True):
            if not all(np.array_equal(f, g) for f, g in zip(a, b, strict=True)):
                raise ValueError(f"Proto2/3 inner fold mismatch for {regime}")
        return proto2

    def add_formula(self):
        sf_h, sf_g = [stack_by_smiles(self.cond[c], formula_vector) for c in ("host_smiles", "guest_smiles")]
        ex_h, ex_g = [stack_by_smiles(self.ext[c], formula_vector) for c in ("host_smiles", "guest_smiles")]
        cols = ["temp_C", "ph_val"]
        self.features["guest_formula"] = (sf_g, ex_g)
        self.features["pair_formula"] = (
            np.column_stack([sf_h, sf_g, self.cond[cols].to_numpy()]),
            np.column_stack([ex_h, ex_g, self.ext_cond[cols].to_numpy()]),
        )

    def matrix(self, kind, fit, evaluate, external=False, deposited=False):
        if kind == "open":
            return self.geometry.matrices(fit, evaluate, external, deposited)
        inside, outside = self.features[kind]
        a, b = inside[fit], (outside if external else inside)[evaluate]
        if kind == "pair_formula":
            return impute_from_fit(a, b, a)
        return a, b


def impute_from_fit(train, test, support):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(np.where(np.isfinite(support), support, np.nan), axis=0)
    center = np.where(np.isfinite(center), center, 0).astype(train.dtype)
    return np.where(np.isfinite(train), train, center), np.where(np.isfinite(test), test, center)


def fit_estimator(model, config, X, y, seed):
    if model.endswith("_Ridge"):
        return make_pipeline(StandardScaler(), Ridge(**config)).fit(X, y)
    forest = RandomForestRegressor(random_state=seed, n_jobs=JOBS, **config).fit(X, y)
    # Predict with fixed tree-reduction order. Parallel accumulation can change the last bit.
    forest.n_jobs = 1
    return forest


def fit_fold(bench, model, kind, y, tr, te, regime, external=False, deposited_idx=None):
    splits = bench.inner(regime, tr)
    inner = [(*bench.matrix(kind, f, v), y[f], y[v]) for f, v in splits if len(v)]
    if not inner:
        raise ValueError(f"No inner validation rows for {regime}, {model}")
    n_validation = sum(len(yv) for _, _, _, yv in inner)
    grid = RIDGE_GRID if model.endswith("_Ridge") else RF_GRID
    best = None
    best_mse = math.inf
    for config in grid:
        sse = 0.0
        for Xf, Xv, yf, yv in inner:
            pred = fit_estimator(model, config, Xf, yf, 0).predict(Xv)
            sse += float(np.sum((yv - pred) ** 2))
        mse = sse / n_validation
        if mse < best_mse:
            best, best_mse = config, mse
    X, Xe = bench.matrix(kind, tr, te, external)
    n_primary = len(te)
    if deposited_idx is not None and len(deposited_idx):
        _, Xd = bench.matrix(kind, tr, deposited_idx, external=True, deposited=True)
        Xe = np.vstack([Xe, Xd])
    if model.endswith("_Ridge"):
        pred = fit_estimator(model, best, X, y[tr], 0).predict(Xe)
        preds = np.broadcast_to(pred, (len(SEEDS), len(pred))).copy()
    else:
        preds = np.vstack([fit_estimator(model, best, X, y[tr], seed).predict(Xe) for seed in SEEDS])
    if not np.isfinite(preds).all():
        raise ValueError(f"Nonfinite predictions for {regime}, {model}")
    return best, best_mse, preds[:, :n_primary], preds[:, n_primary:]


def r2_vector(y, preds):
    sst = float(np.sum((y - y.mean()) ** 2)) if len(y) else 0.0
    return 1.0 - np.sum((preds - y) ** 2, axis=-1) / sst if sst > 1e-12 else np.full(preds.shape[:-1], np.nan)


def mean_defined(x):
    finite = np.asarray(x, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else UNDEFINED


def quantile_defined(x, q):
    finite = np.asarray(x, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.quantile(finite, q)) if len(finite) else UNDEFINED


def dual(value, quantity, signed=False):
    return {
        f"{quantity}_log10_Ka": value,
        f"{quantity}_kcal_mol": (value * (-1 if signed else 1) * KCAL_PER_LOG10
                                 if not isinstance(value, str) else value),
    }


def score(y, pred):
    pred = np.atleast_2d(pred)
    if pred.shape[1] != len(y) or not np.isfinite(pred).all():
        raise ValueError("Prediction shape or finiteness error")
    if not len(y):
        return {"n_eval": 0, "r2": UNDEFINED, "spearman": UNDEFINED,
                **dual(UNDEFINED, "mae"), **dual(UNDEFINED, "rmse"), **dual(UNDEFINED, "bias_pred_minus_obs", True)}
    err = pred - y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stats.ConstantInputWarning)
        rho = [stats.spearmanr(y, p).statistic for p in pred] if len(y) > 1 else []
    r2 = r2_vector(y, pred)
    return {"n_eval": len(y), "r2": mean_defined(r2),
            "r2_seed_sd": float(np.std(r2, ddof=1)) if len(r2) > 1 and np.isfinite(r2).all() else UNDEFINED,
            "spearman": mean_defined(rho), **dual(float(np.mean(np.abs(err))), "mae"),
            **dual(float(np.mean(np.sqrt(np.mean(err**2, axis=1)))), "rmse"),
            **dual(float(np.mean(err)), "bias_pred_minus_obs", signed=True)}


def encode_array(x):
    return json.dumps(np.asarray(x).tolist(), separators=(",", ":"), allow_nan=False)


def resume_fit_rows(name, type_name):
    if not (OUT / name).is_file():
        return {}
    previous = pd.read_csv(OUT / name, keep_default_na=False)
    if "seed_predictions_log10_Ka" not in previous or "record_type" not in previous:
        return {}
    previous = previous.loc[previous.record_type.eq(type_name)]
    return {(r["fold_id"], r["model"]): r for r in previous.to_dict("records")}


def fit_row(model, fold_id, scope, y, pred, tr, result):
    cfg, mse = result[:2]
    return {"record_type": scope, "fold_id": fold_id, "model": model,
            "n_train": len(tr), "selected_config": json.dumps(cfg, sort_keys=True),
            "selected_inner_mse_log10_Ka_squared": mse,
            "selected_inner_mse_kcal_mol_squared": mse * KCAL_PER_LOG10**2,
            "seed_predictions_log10_Ka": encode_array(pred), **score(y, pred)}


def fit_internal(bench, models, name, regimes):
    cached = resume_fit_rows(name, "fold")
    rows, predictions = [], {}
    for sp in bench.splits:
        regime, fold = sp["regime"], sp["fold_id"]
        if regime not in regimes:
            continue
        tr, te = sp["train"], sp["test"]
        for model, kind in models.items():
            key = (fold, model)
            if key in cached:
                row = cached[key]
                pred = np.array(json.loads(row["seed_predictions_log10_Ka"]))
                assert pred.shape == (len(SEEDS), len(te)) and np.isfinite(pred).all()
            else:
                result = fit_fold(bench, model, kind, bench.y, tr, te, regime)
                pred = result[2]
                row = fit_row(model, fold, "fold", bench.y[te], pred, tr, result)
                row["regime"] = regime
                log(f"{model} {fold}: {len(tr)}/{len(te)} train/test, MAE {row['mae_kcal_mol']:.3f} kcal/mol")
            rows.append(row)
            predictions[key] = pred
        if any((fold, model) not in cached for model in models):
            write_csv(name, rows)
    return rows, predictions


def fit_external(bench, models, name, deposited_idx=None, prior_rows=()):
    cached = resume_fit_rows(name, "refit")
    rows, predictions = [], {}
    y_ext = bench.y_ext
    te = bench.ordered_test
    has_deposit = deposited_idx is not None and len(deposited_idx) > 0
    for train_label, tr in bench.train_sets.items():
        for model, kind in models.items():
            key = (train_label, model)
            can_resume = key in cached and (not has_deposit or (train_label, SDF_MODEL) in cached)
            if can_resume:
                use = [model, SDF_MODEL] if has_deposit else [model]
                for name_i in use:
                    row = cached[(train_label, name_i)]
                    actual = np.array(json.loads(row["seed_predictions_log10_Ka"]))
                    idx = te if name_i == model else deposited_idx
                    assert actual.shape == (len(SEEDS), len(idx))
                    full = np.full((len(SEEDS), len(y_ext)), np.nan)
                    full[:, idx] = actual
                    predictions[(train_label, name_i)] = full
                    rows.append(row)
                continue
            result = fit_fold(bench, model, kind, bench.y, tr, te, "host_cold", True, deposited_idx)
            for name_i, idx, actual in [(model, te, result[2])] + (
                    [(SDF_MODEL, deposited_idx, result[3])] if has_deposit else []):
                full = np.full((len(SEEDS), len(y_ext)), np.nan)
                full[:, idx] = actual
                predictions[(train_label, name_i)] = full
                row = fit_row(name_i, train_label, "refit", y_ext[idx], actual, tr, result)
                row["external_row_indices"] = encode_array(idx)
                rows.append(row)
            log(f"{model} external refit {train_label}: {len(te)} ITC")
            write_csv(name, [*prior_rows, *rows])
    for cohort, train_label, idx in bench.cohorts:
        for model in [*models] + ([SDF_MODEL] if has_deposit else []):
            supported = idx if model != SDF_MODEL else idx[np.isin(idx, deposited_idx)]
            preds = predictions[(train_label, model)][:, supported]
            rows.append({"record_type": "cohort", "external_cohort": cohort, "train_regime": train_label,
                         "model": model, "cohort_denominator": len(idx), **score(y_ext[supported], preds)})
            if model == SDF_MODEL:
                rows.append({"record_type": "cohort", "external_cohort": cohort, "train_regime": train_label,
                             "model": OPEN_MODEL + "/deposited_matched_support", "cohort_denominator": len(idx),
                             **score(y_ext[supported], predictions[(train_label, OPEN_MODEL)][:, supported])})
    return rows, predictions


def frozen_prediction_rows(models):
    cols = ["regime", "fold_id", "row_index", "seed", "model", "y_true", "y_pred", "max_pair_sim"]
    frames = [
        pd.read_parquet(INPUT / f"predictions_revised_{filename}.parquet", columns=cols,
                        filters=[("model", "in", list(models))])
        for filename in ("canonical", "family")
    ]
    return pd.concat(frames, ignore_index=True)


def rows_to_folds(bench, df):
    out = {}
    for (fold, model), rows in df.groupby(["fold_id", "model"]):
        te = bench.by_fold[fold]["test"]
        selected = rows.sort_values(["seed", "row_index"])
        if not np.array_equal(selected.row_index.to_numpy(), np.tile(te, len(SEEDS))):
            raise ValueError(f"Misaligned row IDs in frozen {fold}/{model}")
        if not np.allclose(selected.y_true.to_numpy(), np.tile(bench.y[te], len(SEEDS)), rtol=0, atol=5e-7):
            raise ValueError(f"Misaligned labels in frozen {fold}/{model}")
        out[(fold, model)] = selected.y_pred.to_numpy(dtype=float).reshape(len(SEEDS), len(te))
    return out


def pooled(bench, predictions, model, regime):
    selected = sorted((sp for sp in bench.splits if sp["regime"] == regime), key=lambda s: s["fold_id"])
    row_ids = np.concatenate([sp["test"] for sp in selected])
    fold_ids = np.concatenate([np.repeat(sp["fold_id"], len(sp["test"])) for sp in selected])
    pred = np.concatenate([predictions[(sp["fold_id"], model)] for sp in selected], axis=1)
    return row_ids, fold_ids, pred


def crossed_deltas(weights, y, model, comparator):
    y_centered = y - np.mean(y)
    weight_sum = weights.sum(axis=1)
    sst = weights @ (y_centered**2) - (weights @ y_centered)**2 / np.maximum(weight_sum, 1)
    e1 = model - y
    e0 = comparator - y
    dsse = weights @ np.mean(e0**2 - e1**2, axis=0)
    dmae = weights @ np.mean(np.abs(e1) - np.abs(e0), axis=0)
    return np.column_stack([
        dsse / np.where(sst > 1e-12, sst, np.nan),
        dmae / np.where(weight_sum > 0, weight_sum, np.nan),
    ])


def summarize_contrast(draws, point, y, ids, bench, aggregation, block_count):
    result = {"aggregation": aggregation, "bootstrap_scheme": "owen_crossed", "B_requested": BOOT_DRAWS,
              "bootstrap_seed": BOOT_SEED, "n_eval": len(y), "n_unique_measurements": len(np.unique(ids)),
              "n_canonical_hosts": len(np.unique(bench.ch[ids])), "n_canonical_guests": len(np.unique(bench.cg[ids])),
              "n_blocks": block_count, "B_valid_r2": int(np.isfinite(draws[:, 0]).sum()),
              "B_valid_mae": int(np.isfinite(draws[:, 1]).sum())}
    for i, prob, tag in [(0, 0.025, "lo"), (1, 0.975, "hi")]:
        result[f"delta_r2_ci95_{tag}"] = quantile_defined(draws[:, 0], prob)
        result.update(dual(quantile_defined(draws[:, 1], prob), f"delta_mae_ci95_{tag}"))
    result["delta_r2"] = mean_defined([point[0]])
    result.update(dual(mean_defined([point[1]]), "delta_mae"))
    if result["B_valid_r2"]:
        result["p_delta_r2_gt_0"] = float(np.mean(draws[np.isfinite(draws[:, 0]), 0] > 0))
    return result


def bootstrap_slice(bench, ids, y, pred, ref, weights, blocks=None):
    if not blocks:
        return [summarize_contrast(crossed_deltas(weights, y, pred, ref),
                                   crossed_deltas(np.ones((1, len(y))), y, pred, ref)[0],
                                   y, ids, bench, "pooled", 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        draw = np.nanmean([crossed_deltas(weights[:, b], y[b], pred[:, b], ref[:, b]) for b in blocks], axis=0)
        point = np.nanmean([crossed_deltas(np.ones((1, len(b))), y[b], pred[:, b], ref[:, b])[0]
                            for b in blocks], axis=0)
    return bootstrap_slice(bench, ids, y, pred, ref, weights) + [
        summarize_contrast(draw, point, y, ids, bench, "equal_block", len(blocks))]


def owen_weights(bench, ids, rng, consume_marginal_draws=False):
    h = pd.factorize(bench.ch[ids], sort=True)[0]
    g = pd.factorize(bench.cg[ids], sort=True)[0]
    if consume_marginal_draws:
        # Preserve the exact Proto2 RNG stream before its Owen row.
        for scheme in ("host_cluster", "guest_cluster"):
            p2.draw_cluster_weights(h, g, scheme, BOOT_DRAWS, rng)
    return p2.draw_cluster_weights(h, g, "owen_crossed", BOOT_DRAWS, rng)


def run_formula(bench):
    bench.add_formula()
    rows, preds = fit_internal(bench, FORMULA_MODELS, OUT_NAMES["c1"], INTERNAL_COUNTS)
    base = ("PAIR_RF", "guest_only_RF", "AttentiveFP")
    preds.update(rows_to_folds(bench, frozen_prediction_rows(base)))
    for regime in INTERNAL_COUNTS:
        for model in FORMULA_MODELS:
            ids, _, pp = pooled(bench, preds, model, regime)
            rows.append({"record_type": "pooled", "regime": regime, "model": model,
                         "n_unique_measurements": len(np.unique(ids)), **score(bench.y[ids], pp)})
    for regime in ("guest_cold", "double_cold"):
        ids, _, ref = pooled(bench, preds, "PAIR_RF", regime)
        for family in MAJOR_FAMILIES:
            mask = bench.family[ids] == family
            used = ids[mask]
            if not len(used):
                continue
            weights = owen_weights(bench, used, np.random.default_rng(BOOT_SEED))
            for model in (*list(FORMULA_MODELS)[:2], *base):
                _, _, pp = pooled(bench, preds, model, regime)
                row = {"regime": regime, "family": family, "model": model,
                       "n_unique_measurements": len(np.unique(used))}
                yt, pred = bench.y[used], pp[:, mask]
                rows.append({**row, "record_type": "within_family", **score(yt, pred)})
                if model != "PAIR_RF":
                    contrast = bootstrap_slice(bench, used, yt, pred, ref[:, mask], weights)[0]
                    rows.append({**row, "record_type": "within_family_paired", "comparator": "PAIR_RF", **contrast})
    write_csv(OUT_NAMES["c1"], rows)
    external, _ = fit_external(bench, FORMULA_MODELS, OUT_NAMES["c1_external"])
    write_csv(OUT_NAMES["c1_external"], external)


def tree_leaf_paths(tree):
    """Collapse repeated splits on the same feature into one interval and one cover factor."""
    stack = [(0, {})]
    while stack:
        node, path = stack.pop()
        left, right = tree.children_left[node], tree.children_right[node]
        if left == -1:
            features = sorted(path)
            yield features, np.array([path[f] for f in features]), float(tree.value[node, 0, 0])
            continue
        f, cut = int(tree.feature[node]), tree.threshold[node]
        lo, hi, z = path.get(f, (-np.inf, np.inf, 1.0))
        cover = tree.weighted_n_node_samples
        stack.append((right, {**path, f: (max(lo, cut), hi, z * cover[right] / cover[node])}))
        stack.append((left, {**path, f: (lo, min(hi, cut), z * cover[left] / cover[node])}))


@lru_cache(maxsize=32)
def quadrature(size):
    nodes, weights = np.polynomial.legendre.leggauss((size + 1) // 2)
    return (nodes + 1) / 2, weights / 2


def tree_path_shap(tree, X):
    """Exact path-dependent TreeSHAP by the Shapley beta integral on each leaf path.

    With cover factors z and observed path indicators o, the j-th integrand
    is (o_j-z_j) times the product of (1-t)*z_i+t*o_i for i != j.
    The polynomial degree is at most path_size-1, so fixed Gaussian quadrature
    integrates it exactly up to floating point. Unused features are dummy players.
    """
    phi = np.zeros(X.shape, dtype=np.float64)
    for features, bounds, value in tree_leaf_paths(tree):
        if not features or value == 0:
            continue
        lo, hi, z = bounds.T
        xs = X[:, features]
        compatible = (xs > lo) & (xs <= hi)
        shifts = np.arange(len(features), dtype=np.uint32)
        keys = np.sum(compatible.astype(np.uint32) << shifts, axis=1, dtype=np.uint32)
        unique, restore = np.unique(keys, return_inverse=True)
        o = ((unique[:, None] >> shifts) & 1).astype(float)
        t, w = quadrature(len(features))
        diff = o - z
        terms = z[None, None, :] + t[None, :, None] * diff[:, None, :]
        integral = np.einsum("nq,nqj->nj", np.prod(terms, axis=2) * w[None, :], 1.0 / terms)
        phi[:, features] += (value * diff * integral)[restore]
    return phi


def shap_tree_chunk(job):
    trees, X = job
    result = np.zeros(X.shape, dtype=float)
    for tree in trees:
        result += tree_path_shap(tree.tree_, X)
    return result


def check_shap_math():
    from sklearn.tree import DecisionTreeRegressor

    x = np.array([[0, 0, 1], [1, 2, 0], [2, 2, 1], [3, 0, 2], [4, 2, 1], [5, 3, 1]], dtype=np.float32)
    tree = DecisionTreeRegressor(random_state=0).fit(x, [2, 3, 8, -1, 9, 2]).tree_

    def payoff(row, active, node=0):
        l, r = tree.children_left[node], tree.children_right[node]
        if l == -1:
            return tree.value[node, 0, 0]
        f = tree.feature[node]
        if f in active:
            return payoff(row, active, l if row[f] <= tree.threshold[node] else r)
        cover = tree.weighted_n_node_samples
        return (cover[l] * payoff(row, active, l) + cover[r] * payoff(row, active, r)) / cover[node]

    expected = np.zeros_like(x, dtype=float)
    for row_num, row in enumerate(x):
        for f in range(x.shape[1]):
            rest = sorted(set(range(x.shape[1])) - {f})
            for k in range(len(rest) + 1):
                for members in combinations(rest, k):
                    weight = 1 / (x.shape[1] * math.comb(len(rest), k))
                    expected[row_num, f] += weight * (payoff(row, {*members, f}) - payoff(row, set(members)))
    err = float(np.max(np.abs(expected - tree_path_shap(tree, x))))
    if err > 1e-12:
        raise AssertionError(f"TreeSHAP vs exhaustive coalitions mismatch {err:g}")
    return err


def forest_shap(forest, X, pool):
    uniq, restore = np.unique(X, axis=0, return_inverse=True)
    tasks = [(forest.estimators_[i::JOBS], uniq) for i in range(JOBS)]
    shap = sum(pool.map(shap_tree_chunk, tasks)) / len(forest.estimators_)
    base = np.mean([tree.tree_.value[0, 0, 0] for tree in forest.estimators_])
    return shap[restore], float(base)


def donor_decomposition(forest, X_fit, y_fit, family_fit, X_test, y_test):
    fractions = np.zeros((len(X_test), len(p2.ALL_FAMILIES)))
    affinity = np.zeros_like(fractions)
    for estimator, in_bag in zip(forest.estimators_, forest.estimators_samples_, strict=True):
        leaf = estimator.apply(X_fit[in_bag])
        query = estimator.apply(X_test)
        n_nodes = estimator.tree_.node_count
        count = np.bincount(leaf, minlength=n_nodes)[query]
        if not (count > 0).all():
            raise AssertionError("Query reached a leaf without in-bag cover")
        for j, fam in enumerate(p2.ALL_FAMILIES):
            take = family_fit[in_bag] == fam
            fractions[:, j] += np.bincount(leaf[take], minlength=n_nodes)[query] / count
            sums = np.bincount(leaf[take], weights=y_fit[in_bag][take], minlength=n_nodes)
            affinity[:, j] += sums[query] / count
    fractions /= len(forest.estimators_)
    affinity /= len(forest.estimators_)
    return fractions, affinity, affinity - fractions * y_test[:, None]


def physical_groups(names):
    by_kind = {
        "Hydrophobic_Desolvation_and_Cavity_Packing_Size": {
            "MW", "LogP", "Heavy", "MW_sum", "guest_MW_over_host_MW",
            "host_Heavy_minus_guest_Heavy", "guest_Heavy_over_host_Heavy", "LogP_sum",
        },
        "Electrostatic_Charge_and_Portal_IonDipole": {"Charge", "Charge_product", "Charge_sum"},
        "Hydrogen_Bonding_and_Polar_Surface": {
            "TPSA", "HBD", "HBA", "abs_TPSA_difference", "host_HBD_plus_guest_HBA", "host_HBA_plus_guest_HBD",
        },
        "Aromatic_Pi_and_Conformational_Flexibility": {"RotB", "Ring", "ArRing", "FrCSP3"},
    }
    groups = {}
    for name in names:
        key = name.split("_", 1)[1] if name.startswith(("host_", "guest_")) and name.count("_") == 1 else name
        matching = [group for group, keys in by_kind.items() if key in keys]
        if len(matching) != 1:
            raise ValueError(f"Unmapped PAIR32 feature {name}")
        groups[name] = matching[0]
    return groups


def frozen_external_predictions(bench):
    path = OUT / "conformal_stage_cache/external_base_preds.npz"
    with np.load(path) as z:
        result = {tuple(k.split("__", 1)): z[k] for k in z.files}
    if not all(p.shape == (len(SEEDS), len(bench.ext)) and np.isfinite(p).all() for p in result.values()):
        raise ValueError("Frozen external predictions no longer align to 208 rows")
    for train in (FULL, NO_CD, NO_CB):
        result[train, "Naive_50_50"] = (result[train, "PAIR_RF"] + result[train, "AttentiveFP"]) * 0.5
    return result


def run_shap(bench):
    self_test_err = check_shap_math()
    names = bench.schema["pair_descriptor_columns"]
    groups = physical_groups(names)
    full_config = json.loads((OUT / "conformal_stage_cache/full_suprabench_2383_hpo.json").read_text(encoding="utf-8"))
    hpo = pd.read_csv(INPUT / "hpo_selected_configs.csv")
    no_cd_config, = hpo.loc[hpo.fold_id.eq("family_cold/cyclodextrin") & hpo.model.eq("PAIR_RF"), "selected_config"]
    saved_ext = frozen_external_predictions(bench)
    old_internal = rows_to_folds(bench, frozen_prediction_rows(["PAIR_RF"]))
    rows = []
    with futures.ProcessPoolExecutor(max_workers=JOBS) as pool:
        for train_label, config in [(FULL, full_config["PAIR_RF"]["config"]), (NO_CD, json.loads(no_cd_config))]:
            tr = bench.train_sets[train_label]
            scopes = []
            for scope, families, X, labels, indices in [
                ("internal_full_fit" if train_label == FULL else "internal_family_cold",
                 bench.family, bench.xpair, bench.y, np.arange(len(bench.y))),
                ("external_ITC", bench.ext.host_family.to_numpy(), bench.xpair_ext, bench.y_ext, bench.ordered_test),
            ]:
                for fam in (MAJOR_FAMILIES[:-1] if train_label == FULL else ["cyclodextrin"]):
                    idx = indices[families[indices] == fam]
                    if len(idx):
                        scopes.append((scope, fam, X[idx], labels[idx], idx))
            X_all = np.concatenate([rec[2] for rec in scopes])
            for seed in SEEDS:
                forest = fit_estimator("PAIR_RF", config, bench.xpair[tr], bench.y[tr], seed)
                phi, expected = forest_shap(forest, X_all, pool)
                pred = forest.predict(X_all)
                err = float(np.max(np.abs(phi.sum(axis=1) + expected - pred)))
                if err > 1e-9:
                    raise AssertionError(f"TreeSHAP additivity failed for {train_label}, {seed}: {err}")
                start = 0
                for scope, fam, X, y, idx in scopes:
                    current = slice(start, start + len(y))
                    p, values = pred[current], phi[current]
                    start += len(y)
                    common = {"scope": scope, "train_regime": train_label, "family": fam, "seed": seed,
                              "n_eval": len(y), "shap_algorithm": "exact_tree_path_dependent",
                              "max_additivity_error_log10_Ka": err,
                              "max_additivity_error_kcal_mol": err * KCAL_PER_LOG10,
                              "max_exhaustive_self_test_err_log10_Ka": self_test_err,
                              "max_exhaustive_self_test_err_kcal_mol": self_test_err * KCAL_PER_LOG10}
                    if scope == "external_ITC" or train_label == NO_CD:
                        ref = saved_ext[train_label, "PAIR_RF"][seed, idx] if scope == "external_ITC" else (
                            old_internal["family_cold/cyclodextrin", "PAIR_RF"][seed])
                        common.update(dual(float(np.max(np.abs(p - ref))), "max_frozen_replay_difference"))
                    rows.append({**common, "record_type": "baseline", "term": "forest_expected_value",
                                 **dual(expected, "expected_value", True),
                                 **dual(float(y.mean()), "observed_mean", True),
                                 **dual(float(p.mean()), "predicted_mean", True),
                                 **dual(float((p - y).mean()), "bias_pred_minus_obs", True),
                                 "affinity_overprediction_kcal_mol": float((p - y).mean() * KCAL_PER_LOG10),
                                 **dual(float(expected - y.mean()), "baseline_minus_observation", True),
                                 **dual(float(values.sum(axis=1).mean()), "signed_mean_shap", True)})
                    for j, name in enumerate(names):
                        v = values[:, j]
                        rows.append({**common, "record_type": "feature", "term": name, "group": groups[name],
                                     **dual(float(v.mean()), "signed_mean_shap", True),
                                     **dual(float(np.mean(np.abs(v))), "mean_abs_shap")})
                    for group in dict.fromkeys(groups.values()):
                        j = [i for i, name in enumerate(names) if groups[name] == group]
                        net = values[:, j].sum(axis=1)
                        rows.append({**common, "record_type": "physical_group", "term": group, "group": group,
                                     **dual(float(net.mean()), "signed_mean_shap", True),
                                     **dual(float(np.mean(np.abs(net))), "mean_abs_shap"),
                                     **dual(float(np.mean(np.abs(values[:, j]).sum(axis=1))), "mean_sum_abs_feature_shap")})
                    if train_label == NO_CD:
                        W, affinity, bias = donor_decomposition(forest, bench.xpair[tr], bench.y[tr], bench.family[tr], X, y)
                        donor_err = max(float(np.max(np.abs(affinity.sum(axis=1) - p))),
                                        float(np.max(np.abs(bias.sum(axis=1) - (p - y)))))
                        if donor_err > 1e-9 or not np.allclose(W.sum(axis=1), 1, rtol=0, atol=1e-12):
                            raise AssertionError("In-bag donor decomposition does not reconstruct predictions")
                        for j, donor in enumerate(p2.ALL_FAMILIES):
                            train_weight = float(np.mean(bench.family[tr] == donor))
                            leaf_weight = float(W[:, j].mean())
                            rows.append({**common, "record_type": "in_bag_donor", "term": donor,
                                         "train_row_fraction": train_weight, "leaf_weight_fraction": leaf_weight,
                                         "leaf_enrichment": leaf_weight / train_weight if train_weight else UNDEFINED,
                                         **dual(float(affinity[:, j].mean()), "weighted_donor_prediction", True),
                                         **dual(float(bias[:, j].mean()), "bias_pred_minus_obs", True),
                                         "affinity_overprediction_kcal_mol": float(bias[:, j].mean() * KCAL_PER_LOG10),
                                         **dual(donor_err, "max_donor_additivity_error")})
                log(f"Exact TreeSHAP {train_label}, seed {seed}. Maximum additivity error {err:.3g}.")
                write_csv(OUT_NAMES["shap"], rows)
    frame = pd.DataFrame(rows)
    keys = ["record_type", "scope", "train_regime", "family", "term"]
    numeric = [c for c in frame.select_dtypes("number") if c != "seed"]
    avg = frame.groupby(keys, as_index=False, sort=False)[numeric].mean()
    avg["seed"] = "five_seed_mean"
    avg["group"] = avg.term.map(groups).fillna(avg.term.where(avg.record_type.eq("physical_group")))
    avg["shap_algorithm"] = "exact_tree_path_dependent"
    write_csv(OUT_NAMES["shap"], pd.concat([frame, avg], ignore_index=True))


FP = {chiral: rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=chiral)
      for chiral in (False, True)}
COLD_REGIMES = ("host_cold", "guest_cold", "double_cold")


@lru_cache(maxsize=None)
def fingerprint(smi, chiral):
    return FP[chiral].GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))


def condition_buckets(df, external=False):
    out = df.copy()
    if external:
        # Freeze the same pH and temperature edges observed in the released condition ledger.
        t = out.temp_C.round(8)
        p = out.ph_val
        out["temp_bucket"] = np.select([t.isna(), t.between(20, 30)], ["missing", "~25"], default="other")
        out["ph_bucket"] = np.select([p.isna(), p < 6, p <= 8], ["missing", "acidic", "neutral"], default="basic")
        out["solvent_bucket"] = out.solvent_bucket.replace({"ambiguous_water_isotope": "complex"})
    return out


def add_chiral_features(bench):
    cat = bench.schema["condition_one_hot"]["columns"]
    columns = [c for c in cat if not c.startswith("source_")]
    external = condition_buckets(bench.ext_cond, external=True)
    x_internal = bench.conditions[:, [cat.index(c) for c in columns]]
    x_external = np.column_stack([
        external[c.rsplit("_", 1)[0]].astype(str).eq(c.rsplit("_", 1)[1]).to_numpy()
        for c in columns
    ])
    for chiral, label in [(False, "achiral"), (True, "chiral")]:
        x = []
        for table, conditions, pair in [(bench.cond, x_internal, bench.xpair),
                                         (bench.ext, x_external, bench.xpair_ext)]:
            h = stack_by_smiles(table.host_smiles, lambda s: fingerprint(s, chiral))
            g = stack_by_smiles(table.guest_smiles, lambda s: fingerprint(s, chiral))
            ecfp = sparse.csr_matrix(np.column_stack([h, g, conditions]).astype(np.float32))
            x.append((ecfp, sparse.hstack([pair, ecfp], format="csr")))
        bench.features["ecfp_" + label] = (x[0][0], x[1][0])
        bench.features["pair_ecfp_" + label] = (x[0][1], x[1][1])


@lru_cache(maxsize=None)
def stereo_info(smi):
    mol = Chem.MolFromSmiles(smi)
    stereo = Chem.FindPotentialStereo(mol)
    # Count graph stereo annotations without generating full CIP priority
    # digraphs, which can exceed RDKit's node limit in bridged macrocycles.
    centers = [s for s in stereo if s.type == Chem.StereoType.Atom_Tetrahedral]
    specified = sum(s.specified == Chem.StereoSpecified.Specified for s in centers)
    possible = len(centers)
    unspecified = sum(s.specified != Chem.StereoSpecified.Specified for s in stereo)
    plain = Chem.Mol(mol)
    Chem.RemoveStereochemistry(plain)
    exact_without_stereo = Chem.MolToSmiles(plain, isomericSmiles=True)
    mirror = Chem.Mol(mol)
    for atom in mirror.GetAtoms():
        atom.InvertChirality()
    return {
        "achiral": Chem.MolToSmiles(mol, isomericSmiles=False),
        "isomeric": smi, "assigned_centers": specified, "potential_centers": possible,
        "unassigned_stereo": unspecified, "exact_without_stereo": exact_without_stereo,
        "mirror": Chem.MolToSmiles(mirror, isomericSmiles=True),
    }


def stereo_relation(a, b):
    x, y = stereo_info(a), stereo_info(b)
    if x["exact_without_stereo"] != y["exact_without_stereo"]:
        return "isotope_or_nonstereo_difference"
    if x["unassigned_stereo"] or y["unassigned_stereo"]:
        return "partial_or_unspecified_stereo"
    if a == y["mirror"] and b == x["mirror"]:
        return "enantiomers"
    return "diastereomers"


def stereo_table(table, conditions, y):
    df = conditions[["solvent_bucket", "temp_bucket", "ph_bucket", "temp_C", "ph_val"]].copy()
    for role in ("host", "guest"):
        identity = table[f"{role}_smiles"].map(active_smiles).map(stereo_info)
        for field in ("achiral", "isomeric", "assigned_centers", "potential_centers"):
            df[f"{role}_{field}"] = identity.map(lambda x: x[field])
    df["host_chirality"] = np.select(
        [df.host_assigned_centers > 0, df.host_potential_centers > 0],
        ["assigned_chiral_host", "stereo_unspecified_host"], default="no_detected_host_center",
    )
    df["y"] = y
    df["medium_exact"] = table["buffer"].fillna("missing") if "buffer" in table else df.solvent_bucket
    return df


def find_stereopairs(df, scope):
    pair_rows, floor_rows, seen = [], [], {}
    for matching, condition_keys in [("strict_condition_buckets", ["solvent_bucket", "temp_bucket", "ph_bucket"]),
                                     ("relaxed_same_host", [])]:
        keys = ["host_achiral", "guest_achiral", *condition_keys]
        group_floors = []
        for key, base in df.groupby(keys, sort=True, dropna=False):
            if base.guest_isomeric.nunique() < 2:
                continue
            for hs, group in base.groupby("host_isomeric", sort=True):
                variants = sorted(group.guest_isomeric.unique())
                if len(variants) < 2:
                    continue
                kept = set()
                group_id = hashlib.sha256(repr((key, hs)).encode()).hexdigest()[:20]
                for a, b in combinations(variants, 2):
                    relation = stereo_relation(a, b)
                    confirmed = relation in ("enantiomers", "diastereomers")
                    aa, bb = group[group.guest_isomeric.eq(a)], group[group.guest_isomeric.eq(b)]
                    delta = float(bb.y.mean() - aa.y.mean())
                    common = {"scope": scope, "match_type": matching, "group_id": group_id,
                              "host_isomeric_smiles": hs, "host_class": group.host_chirality.iloc[0],
                              "guest_a": a, "guest_b": b, "stereo_relation": relation, "confirmed_stereoisomers": confirmed}
                    pair_rows.append({**common, "record_type": "isomer_mean_pair",
                                      "n_records_a": len(aa), "n_records_b": len(bb),
                                      **dual(delta, "delta_b_minus_a", True), **dual(abs(delta), "abs_experimental_delta")})
                    if confirmed:
                        kept.update([a, b])
                    for row_a, obs_a in aa.iterrows():
                        for row_b, obs_b in bb.iterrows():
                            exact = all(
                                obs_a[k] == obs_b[k] or (pd.isna(obs_a[k]) and pd.isna(obs_b[k]))
                                for k in ("temp_C", "ph_val", "medium_exact")
                            )
                            dy = obs_b.y - obs_a.y
                            row = {**common, "record_type": "measurement_pair", "row_a": row_a, "row_b": row_b,
                                   "exact_recorded_conditions_equal": exact,
                                   **dual(float(dy), "delta_b_minus_a", True),
                                   **dual(float(abs(dy)), "abs_experimental_delta")}
                            pair_rows.append(row)
                            if confirmed:
                                seen.setdefault(matching, []).append(row)
                if kept:
                    well = group[group.guest_isomeric.isin(kept)]
                    group_floors.append((group.host_chirality.iloc[0], group_id, well.y.to_numpy(),
                                         well.groupby("guest_isomeric").y.mean().to_numpy()))
        for host_class in ("all_hosts", *df.host_chirality.unique()):
            use = [r for r in group_floors if r[0] == host_class or host_class == "all_hosts"]
            pairs = [r for r in pair_rows if r["match_type"] == matching and r["confirmed_stereoisomers"]
                     and (r["host_class"] == host_class or host_class == "all_hosts")]
            for unit, j, pair_type in [("measurement", 2, "measurement_pair"), ("isomer_mean", 3, "isomer_mean_pair")]:
                y_groups = [row[j] for row in use]
                y = np.concatenate(y_groups) if y_groups else np.array([])
                sse = sum(float(np.sum((v - v.mean())**2)) for v in y_groups)
                sst = float(np.sum((y - y.mean())**2)) if len(y) else 0.0
                delta = [r["abs_experimental_delta_log10_Ka"] for r in pairs if r["record_type"] == pair_type]
                rmse = math.sqrt(sse / len(y)) if len(y) else UNDEFINED
                floor_rows.append({"record_type": "chirality_blind_floor", "scope": scope, "match_type": matching,
                                   "host_class": host_class, "unit": unit, "n_groups": len(use),
                                   "n_pairs": len(delta), "n_observations": len(y),
                                   "r2_ceiling": 1 - sse / sst if sst > 1e-12 else UNDEFINED,
                                   "mse_floor_log10_Ka_squared": sse / len(y) if len(y) else UNDEFINED,
                                   "mse_floor_kcal_mol_squared": sse / len(y) * KCAL_PER_LOG10**2 if len(y) else UNDEFINED,
                                   **dual(rmse, "rmse_floor"),
                                   **dual(float(np.mean(delta)) if delta else UNDEFINED, "mean_pair_abs_delta"),
                                   **dual(float(np.median(delta)) if delta else UNDEFINED, "median_pair_abs_delta"),
                                   **dual(float(np.max(delta)) if delta else UNDEFINED, "max_pair_abs_delta")})
    for role in ("host", "guest"):
        for designation, mask in [("assigned", df[f"{role}_assigned_centers"] > 0),
                                  ("potential", df[f"{role}_potential_centers"] > 0),
                                  ("unspecified_only", (df[f"{role}_potential_centers"] > 0) &
                                   (df[f"{role}_assigned_centers"] == 0))]:
            cols = [f"{role}_isomeric", f"{role}_assigned_centers", f"{role}_potential_centers"]
            for key, group in df.loc[mask].groupby(cols, sort=True):
                pair_rows.append({"record_type": "stereo_inventory", "scope": scope, "role": role,
                                  "designation": designation, "active_smiles": key[0], "n_assigned_centers": key[1],
                                  "n_potential_centers": key[2], "n_measurements": len(group)})
    return pair_rows + floor_rows, seen


def load_unimol(bench):
    parent = OUT / "_stage_cache/fm_frozen_checkpoints"
    result = {}
    for sp in bench.splits:
        fold = sp["fold_id"]
        file = parent / ("UniMol_3D_" + fold.replace("/", "_") + ".npz")
        with np.load(file) as z:
            for k in ("train", "test"):
                if not np.array_equal(z[k], sp[k]):
                    raise ValueError(f"Frozen UniMol checkpoint {k} mismatch on {fold}")
            for m in ("MLP", "RF"):
                a = z[m]
                if a.shape != (len(SEEDS), len(sp["test"])) or not np.isfinite(a).all():
                    raise ValueError(f"Frozen UniMol coverage mismatch on {fold}/{m}")
                result[(fold, f"UniMol_3D_{m}")] = a
    return result


def prediction_pair_rows(pairs, preds, index, scope, fold_id, bench, train_idx):
    rows = []
    if not pairs:
        return rows
    map_row = {int(r): j for j, r in enumerate(index)}
    for pair in pairs:
        a, b = int(pair["row_a"]), int(pair["row_b"])
        if a not in map_row or b not in map_row:
            continue
        for model, p in preds.items():
            kind = CHIRAL_MODELS.get(model)
            event = p[:, map_row[b]] - p[:, map_row[a]]
            dy = float(pair["delta_b_minus_a_log10_Ka"])
            rec = {"record_type": "within_pair_prediction", "scope": scope, "fold_id": fold_id, "model": model,
                   "match_type": pair["match_type"], "group_id": pair["group_id"],
                   "row_a": a, "row_b": b, "host_class": pair["host_class"],
                   "stereo_relation": pair["stereo_relation"],
                   "exact_recorded_conditions_equal": pair["exact_recorded_conditions_equal"],
                   **dual(dy, "delta_b_minus_a", True),
                   **dual(float(np.mean(event)), "mean_predicted_delta_b_minus_a", True),
                   **dual(float(np.mean(np.abs(event))), "mean_abs_predicted_delta"),
                   "n_seeds": len(event), "n_predicted_ties": int(np.sum(np.abs(event) < 1e-12)),
                   "n_sign_agree": int(np.sum((np.abs(event) >= 1e-12) & (np.sign(event) == np.sign(dy)))),
                   "experimental_tie": abs(dy) < 1e-12}
            if kind:
                x = bench.features[kind][int(scope == "external_ITC")]
                identical = (x[a] != x[b]).nnz == 0
                rec["features_identical"] = identical
                if identical and np.any(event != 0):
                    raise AssertionError(f"Identical feature pairs gave unequal {model} predictions")
            rows.append(rec)
    return rows


def run_chirality(bench):
    add_chiral_features(bench)
    int_stereo = stereo_table(bench.cond, bench.cond, bench.y)
    ext_stereo = stereo_table(bench.ext, condition_buckets(bench.ext_cond, external=True), bench.y_ext).loc[bench.ordered_test]
    internal_audit, int_pairs = find_stereopairs(int_stereo, "internal")
    external_audit, ext_pairs = find_stereopairs(ext_stereo, "external_ITC")
    audit = internal_audit + external_audit
    write_csv(OUT_NAMES["chirality"], audit)
    rows, preds = fit_internal(bench, CHIRAL_MODELS, OUT_NAMES["c2"], COLD_REGIMES)
    ext_rows, ext_preds = fit_external(bench, CHIRAL_MODELS, OUT_NAMES["c2"], prior_rows=rows)
    preds.update(rows_to_folds(bench, frozen_prediction_rows(["PAIR_RF"])))
    preds.update(load_unimol(bench))
    ext_preds.update(frozen_external_predictions(bench))
    comparisons = [*CHIRAL_MODELS, "PAIR_RF", "UniMol_3D_MLP", "UniMol_3D_RF"]
    prediction_rows = []
    for regime in COLD_REGIMES:
        selected = [sp for sp in bench.splits if sp["regime"] == regime]
        strict_ids = {p[col] for p in int_pairs.get("strict_condition_buckets", []) for col in ("row_a", "row_b")}
        relax_ids = {p[col] for p in int_pairs.get("relaxed_same_host", []) for col in ("row_a", "row_b")}
        for m in comparisons:
            ids, _, p = pooled(bench, preds, m, regime)
            for stratum, mask in [("all_outer_test", np.ones(len(ids), dtype=bool)),
                                  ("strict_stereoisomer_rows", np.isin(ids, list(strict_ids))),
                                  ("relaxed_stereoisomer_rows", np.isin(ids, list(relax_ids)))]:
                rows.append({"record_type": "pooled", "regime": regime, "scope": "internal", "stratum": stratum,
                             "model": m, "n_unique_measurements": len(np.unique(ids[mask])),
                             **score(bench.y[ids[mask]], p[:, mask])})
        for sp in selected:
            fold = sp["fold_id"]
            prediction_rows += prediction_pair_rows(
                [r for k in int_pairs for r in int_pairs[k]], {m: preds[fold, m] for m in comparisons},
                sp["test"], "internal", fold, bench, sp["train"],
            )
    for scope, train, idx in bench.cohorts:
        ext_models = [m for m in [*CHIRAL_MODELS, "PAIR_RF"] if (train, m) in ext_preds]
        for stratum, plist in ext_pairs.items():
            select = {r[c] for r in plist for c in ("row_a", "row_b")}
            i = idx[np.isin(idx, list(select))]
            for m in ext_models:
                rows.append({"record_type": "pooled", "scope": "external_ITC", "external_cohort": scope,
                             "train_regime": train, "stratum": stratum, "model": m,
                             **score(bench.y_ext[i], ext_preds[train, m][:, i])})
        if scope in ("ext_itc_all_178", "ext_ood_cyclodextrin_all_itc_71"):
            prediction_rows += prediction_pair_rows(
                [r for k in ext_pairs for r in ext_pairs[k]], {m: ext_preds[train, m][:, idx] for m in ext_models},
                idx, "external_ITC", scope, bench, bench.train_sets[train],
            )
    if not prediction_rows:
        log("C2. No two confirmed stereoisomer measurements shared a test fold.")
    else:
        pf = pd.DataFrame(prediction_rows)
        pf["evaluation"] = np.where(pf.scope.eq("internal"), pf.fold_id.str.split("/").str[0], pf.fold_id)
        for keys, sub in pf.groupby(["scope", "evaluation", "match_type", "model"], sort=True):
            judged = sub.loc[~sub.experimental_tie]
            denom = int(judged.n_seeds.sum())
            audit.append({"record_type": "within_pair_summary", "scope": keys[0], "fold_id": keys[1],
                          "match_type": keys[2], "model": keys[3], "n_pair_appearances": len(sub),
                          "n_unique_measurement_pairs": sub[["row_a", "row_b"]].drop_duplicates().shape[0],
                          "n_directional_seed_pairs": denom,
                          "sign_agreement_fraction": float(judged.n_sign_agree.sum() / denom) if denom else UNDEFINED,
                          "predicted_tie_fraction": float(sub.n_predicted_ties.sum() / sub.n_seeds.sum()),
                          **dual(float(sub.mean_abs_predicted_delta_log10_Ka.mean()), "mean_abs_predicted_delta")})
    write_csv(OUT_NAMES["chirality"], audit + prediction_rows)
    write_csv(OUT_NAMES["c2"], rows + ext_rows)


ION_RULES = {
    "quaternary_ammonium": ("[N+;X4;H0;!$([N+]-[!#6])]", None),
    "amidine_guanidine": ("[C;X3](~[N])=[N]", (12.0, 13.0)),
    "aliphatic_amine": ("[N;X3,X4;+0,+1;!$([N]-[!#6;!#1]);!$([N]-[a]);"
                       "!$([N]-[C,S,P]=[O,S,N]);!$([N+;H0]);!$([N]=*)]", (9.5, 10.5)),
    "carboxyl": ("[CX3](=[OX1])[O;H1,-1]", (4.2, 4.8)),
    "sulfonic": ("[SX4](=[OX1])(=[OX1])[O;H1,-1]", (-2.0, 2.0)),
    "phosphonic_first": ("[PX4;!$([P]-[O]-[#6])](=[OX1])([O;H1,-1])[O;H1,-1]", (-2.0, 2.0)),
}
ION_SMARTS = {name: Chem.MolFromSmarts(pattern) for name, (pattern, _) in ION_RULES.items()}


@lru_cache(maxsize=None)
def ion_sites(smi):
    m = Chem.MolFromSmiles(smi)
    found = {name: m.GetSubstructMatches(pattern) for name, pattern in ION_SMARTS.items()}
    if any(pattern is None for pattern in ION_SMARTS.values()):
        raise AssertionError("Invalid ionization SMARTS")
    amidine_n = set()
    sites = []
    for carbon in sorted({match[0] for match in found["amidine_guanidine"]}):
        atoms = [a for a in m.GetAtomWithIdx(carbon).GetNeighbors() if a.GetAtomicNum() == 7]
        amidine_n.update(a.GetIdx() for a in atoms)
        sites.append(("amidine_guanidine", sum(a.GetFormalCharge() for a in atoms)))
    for name, matches in found.items():
        if name == "amidine_guanidine":
            continue
        for match in matches:
            if name == "aliphatic_amine" and match[0] in amidine_n:
                continue
            charged_atoms = match[2:] if name.startswith("phosphonic") else match[-1:]
            charge = sum(m.GetAtomWithIdx(i).GetFormalCharge() for i in charged_atoms)
            sites.append((name, charge))
    return tuple(sites)


def site_expectation(kind, actual, ph):
    if kind == "quaternary_ammonium":
        return "consistent", 1
    pka_lo, pka_hi = ION_RULES[kind][1]
    if pka_lo <= ph <= pka_hi:
        return "pka_window_ambiguous", actual
    if kind in ("amidine_guanidine", "aliphatic_amine"):
        expected = 1 if ph < pka_lo else 0
        return ("consistent" if actual == expected else ("free_base" if expected else "charged_other")), expected
    expected = -1 if ph > pka_hi else 0
    if kind == "phosphonic_first" and expected == -1 and actual <= -1:
        return "consistent_first_deprotonation", actual
    return ("consistent" if actual == expected else ("free_acid" if expected else "charged_other")), expected


def microspecies(smi, ph):
    sites = ion_sites(smi)
    if not np.isfinite(ph):
        return "ph_missing"
    if not sites:
        return "no_covered_site"
    states = {site_expectation(kind, actual, float(ph))[0] for kind, actual in sites}
    for flags, name in [({"free_acid", "free_base"}, "free_acid_or_free_base"),
                        ({"charged_other"}, "other_charge_mismatch"),
                        ({"pka_window_ambiguous"}, "pka_window_ambiguous"),
                        ({"consistent_first_deprotonation"}, "first_deprotonation_consistent")]:
        if states & flags:
            return name
    return "site_consistent"


def exact_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid curation SMILES {smiles}")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def protonation_pairs(bench):
    path = REV / "01_curation"
    members = pd.read_csv(path / "47_groups_curation_table.tsv", sep="\t")
    summary = pd.read_csv(path / "47_groups_summary_table.tsv", sep="\t")
    accept = summary.loc[summary.chemist_adjudication_status.eq("ACCEPT_OPERATIONAL_MERGE")]
    if len(accept) != 44 or len(summary) != 47 or len(members) != 106:
        raise ValueError(f"Curation denominator changed. {len(accept)}/{len(summary)} accepted and {len(members)} members")
    df = bench.cond.assign(y=bench.y, host_exact=bench.cond.host_smiles.map(exact_graph),
                           guest_exact=bench.cond.guest_smiles.map(exact_graph))
    records = []
    for g in accept.itertuples():
        group = members.loc[members.group_num.eq(g.group_num)]
        if not group.chemist_adjudication_status.eq("ACCEPT_OPERATIONAL_MERGE").all():
            raise ValueError(f"Curation status mismatch {g.group_num}")
        role = g.role
        other = "host" if role == "guest" else "guest"
        key_to_member = {exact_graph(m.original_smiles): m.member_identity_id for m in group.itertuples()}
        selected = df.loc[df[f"{role}_exact"].isin(key_to_member)].copy()
        selected["member"] = selected[f"{role}_exact"].map(key_to_member)
        if len(selected) != int(g.total_records_2383):
            raise ValueError(f"Curation measurement join mismatch for {g.group_num}: {len(selected)} vs {g.total_records_2383}")
        matches = []
        for partner, rows in selected.groupby(f"{other}_exact", sort=True):
            for ma, mb in combinations(sorted(rows.member.unique()), 2):
                aa, bb = rows[rows.member.eq(ma)], rows[rows.member.eq(mb)]
                for ai, a in aa.iterrows():
                    for bi, b in bb.iterrows():
                        bucket_match = all(a[k] == b[k] for k in ("solvent_bucket", "temp_bucket", "ph_bucket"))
                        exact = bucket_match and pd.notna(a.temp_C) and pd.notna(a.ph_val) and (
                            a.temp_C == b.temp_C and a.ph_val == b.ph_val)
                        dy = float(b.y - a.y)
                        match = {"record_type": "curated_encoding_pair", "scope": "internal",
                                 "group_num": g.group_num, "role": role, "match_partner_role": other,
                                 "matched_partner_smiles": partner, "member_a": ma, "member_b": mb,
                                 "row_a": ai, "row_b": bi, "matched_buckets": bucket_match,
                                 "matched_reported_conditions": exact, "same_source_bucket": a.source == b.source,
                                 **dual(dy, "delta_b_minus_a", True), **dual(abs(dy), "abs_experimental_delta")}
                        matches.append(match)
        records.extend(matches)
        records.append({"record_type": "curation_group_coverage", "scope": "internal", "group_num": g.group_num,
                        "role": role, "n_members": len(group), "n_measurements": len(selected), "n_pairs": len(matches),
                        "n_same_bucket_pairs": sum(row["matched_buckets"] for row in matches),
                        "n_exact_condition_pairs": sum(row["matched_reported_conditions"] for row in matches)})
    for role in ("host", "guest"):
        for stratum, predicate in [("all_partner_matched", lambda x: True),
                                   ("matched_buckets", lambda x: x["matched_buckets"]),
                                   ("matched_reported_conditions", lambda x: x["matched_reported_conditions"])]:
            vals = [r["abs_experimental_delta_log10_Ka"] for r in records
                    if r["record_type"] == "curated_encoding_pair" and r["role"] == role and predicate(r)]
            records.append({"record_type": "curation_summary", "scope": "internal", "role": role, "stratum": stratum,
                            "n_accepted_groups": int(accept.role.eq(role).sum()), "n_pairs": len(vals),
                            **dual(mean_defined(vals), "mean_pair_abs_delta"),
                            **dual(quantile_defined(vals, .5), "median_pair_abs_delta"),
                            **dual(quantile_defined(vals, 1), "max_pair_abs_delta")})
    return records


def condition_strata(cond):
    solv = cond.solvent_bucket.to_numpy()
    aq = np.isin(solv, ["water", "buffer"])
    return {
        "all": np.ones(len(cond), dtype=bool),
        "water": solv == "water",
        "buffer": solv == "buffer",
        "aqueous_23_to_27_C": aq & cond.temp_C.round(8).between(23, 27).to_numpy(),
        "outside_water_buffer": ~aq,
        **{f"recorded_medium_{s}": solv == s for s in sorted(set(solv) - {"water", "buffer"})},
    }


def microspecies_strata(df, cond, scope, index):
    rows, strata = [], {}
    for role in ("host", "guest"):
        smi = df[f"{role}_smiles"].map(active_smiles)
        status = np.array([microspecies(smi.iloc[i], cond.ph_val.iloc[i]) for i in range(len(df))])
        finite = cond.ph_val.notna().to_numpy()
        aq = cond.solvent_bucket.isin(["water", "buffer"]).to_numpy()
        for name, denom in [("all_reported_pH", finite),
                            ("aqueous_neutral_pH_6.5_to_8", finite & aq & cond.ph_val.between(6.5, 8).to_numpy())]:
            applicable = denom & (status != "no_covered_site")
            for state in sorted(set(status[denom])):
                mask = denom & (status == state)
                n = int(mask[index].sum())
                n_total, n_site = int(denom[index].sum()), int(applicable[index].sum())
                rows.append({"record_type": "microspecies_counts", "scope": scope, "role": role,
                             "stratum": name, "microspecies_status": state,
                             "n_rows": n, "n_denominator_reported_pH": n_total, "n_denominator_site_covered": n_site,
                             "fraction_of_reported_pH": n / n_total if n_total else UNDEFINED,
                             "fraction_of_site_covered": n / n_site if n_site and state != "no_covered_site" else UNDEFINED})
                if state != "no_covered_site":
                    strata[f"{role}/{name}/{state}"] = mask
        for i in index:
            rows.append({"record_type": "microspecies_measurement", "scope": scope, "role": role,
                         "row_index": i, "active_smiles": smi.iloc[i], "physical_pH": cond.ph_val.iloc[i],
                         "solvent_bucket": cond.solvent_bucket.iloc[i], "microspecies_status": status[i],
                         "n_covered_sites": len(ion_sites(smi.iloc[i])),
                         "covered_site_encodings": json.dumps(ion_sites(smi.iloc[i]))})
    return rows, strata


def null_envelope(y, preds, names):
    all_null = np.stack([preds[name] for name in names])
    ix = np.argmin(np.sum((all_null - y)**2, axis=2), axis=0)
    return all_null[ix, np.arange(len(SEEDS))], ";".join(names[i] for i in ix)


def run_medium(bench):
    rows = protonation_pairs(bench)
    int_rows, int_strata = microspecies_strata(bench.cond, bench.cond, "internal", np.arange(len(bench.y)))
    ext_rows, ext_strata = microspecies_strata(bench.ext, bench.ext_cond, "external_ITC", bench.ordered_test)
    rows.extend([*int_rows, *ext_rows])
    models = ["PAIR_RF", "AttentiveFP", "Naive_50_50"]
    nulls = p3.TUNED_NULLS_INTERNAL
    cols = ["fold_id", "row_index", "regime", "model", "seed", "y_true", "y_pred", "hw90_sim_weighted_conformal"]
    saved = pd.concat([
        pd.read_parquet(OUT / f"conformal_{scope}_preds.parquet", columns=cols,
                        filters=[("model", "in", models + nulls)]) for scope in ("canonical", "family")
    ], ignore_index=True)
    frozen = rows_to_folds(bench, saved)
    widths = {(fold, model): sub.sort_values("row_index").hw90_sim_weighted_conformal.to_numpy(dtype=float)
              for (fold, model), sub in saved.loc[saved.seed.eq(0) & saved.model.isin(models)].groupby(["fold_id", "model"])}
    int_strata = {**condition_strata(bench.cond), **int_strata}
    all_regimes = [(r, sorted([s for s in bench.splits if s["regime"] == r], key=lambda s: s["fold_id"]))
                   for r in INTERNAL_COUNTS]
    all_regimes += [(s["fold_id"], [s]) for s in bench.splits if s["regime"] == "family_cold"]
    for regime, sps in all_regimes:
        ids = np.concatenate([s["test"] for s in sps])
        by_model = {m: np.concatenate([frozen[s["fold_id"], m] for s in sps], axis=1) for m in models + nulls}
        by_width = {m: np.concatenate([widths[s["fold_id"], m] for s in sps]) for m in models}
        for stratum, eligible in int_strata.items():
            take = eligible[ids]
            y = bench.y[ids[take]]
            p = {m: values[:, take] for m, values in by_model.items()}
            p_best, selected = null_envelope(y, p, nulls)
            common = {"record_type": "stratified_oof", "scope": "internal", "regime": regime, "stratum": stratum,
                      "n_unique_measurements": len(np.unique(ids[take])), "cohort_denominator": len(ids)}
            if len(y):
                rows.append({**common, "model": "best_tuned_null_heldout_envelope", "null_models_by_seed": selected,
                             **score(y, p_best)})
            for model in models:
                width = by_width[model][take]
                finite = np.isfinite(width) & (width >= 0)
                ensemble = p[model].mean(axis=0)
                rows.append({**common, "model": model, **score(y, p[model]),
                             "n_interval_rows": int(finite.sum()),
                             "picp90": float(np.mean(np.abs(y[finite] - ensemble[finite]) <= width[finite]))
                             if finite.any() else UNDEFINED,
                             **dual(mean_defined(width[finite]), "mean_halfwidth90"),
                             **dual(quantile_defined(width[finite], 0.5), "median_halfwidth90")})
    external = frozen_external_predictions(bench)
    ext_strata = {**condition_strata(bench.ext_cond), **ext_strata}
    for cohort, train, ids in bench.cohorts:
        if train not in (FULL, NO_CD, NO_CB):
            continue
        for stratum, eligible in ext_strata.items():
            selected = ids[eligible[ids]]
            y = bench.y_ext[selected]
            p = {m: external[train, m][:, selected] for m in models + p3.NULLS_EXTERNAL}
            best, chosen = null_envelope(y, p, p3.NULLS_EXTERNAL)
            common = {"record_type": "stratified_external", "scope": "external_ITC", "external_cohort": cohort,
                      "train_regime": train, "stratum": stratum, "cohort_denominator": len(ids)}
            for model, values in [*( (m, p[m]) for m in models), ("best_tuned_null_heldout_envelope", best)]:
                rows.append({**common, "model": model, "null_models_by_seed": chosen if model.startswith("best") else NOT_APPLICABLE,
                             "interval_status": "frozen_external_rowwise_widths_unavailable",
                             **score(y, values)})
    write_csv(OUT_NAMES["medium"], rows)


@lru_cache(maxsize=None)
def c4_guest_chemistry(raw):
    smi = active_smiles(raw)
    mol = Chem.MolFromSmiles(smi)
    rings = mol.GetRingInfo().AtomRings()
    aromatic = any(a.GetIsAromatic() for a in mol.GetAtoms())
    # These are disjoint graph-topology bins, not assignments of a binding mechanism.
    scaffold = ("aromatic" if aromatic else "bicyclic_or_polycyclic_aliphatic" if len(rings) >= 2
                else "monocyclic_alicyclic" if rings else "acyclic_aliphatic")
    charge = Chem.GetFormalCharge(mol)
    return {"canonical_smiles": smi, "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
            "formal_charge_encoded": charge,
            "charge_class": "cationic" if charge > 0 else "anionic" if charge < 0 else "neutral",
            "scaffold_class": scaffold, "MolLogP": float(Descriptors.MolLogP(mol)),
            "n_heavy": mol.GetNumHeavyAtoms(), "n_covered_ionization_sites": len(ion_sites(smi)),
            "n_active_fragments": len(Chem.GetMolFrags(mol)),
            "n_HBD": rdMolDescriptors.CalcNumHBD(mol), "n_HBA": rdMolDescriptors.CalcNumHBA(mol)}


@lru_cache(maxsize=None)
def c4_preorganization(raw):
    from rdkit.Chem import Lipinski

    mol = Chem.MolFromSmiles(active_smiles(raw))
    macro_atoms = {i for ring in mol.GetRingInfo().AtomRings() if len(ring) >= 12 for i in ring}
    heavy_bonds = [b for b in mol.GetBonds()
                   if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]
    rotatable = {tuple(sorted(match)) for match in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts)
                 if not mol.GetBondBetweenAtoms(*match).IsInRing()}
    atom_fraction = len(macro_atoms) / max(mol.GetNumHeavyAtoms(), 1)
    bond_fraction = len(rotatable) / max(len(heavy_bonds), 1)
    return {"macrocyclic_ring_atom_fraction": atom_fraction,
            "rotatable_nonring_bond_fraction": bond_fraction,
            "preorganization_graph_index": atom_fraction - bond_fraction}


def c4_ratio(volume, cavity):
    volume, cavity = np.broadcast_arrays(np.asarray(volume, dtype=float), np.asarray(cavity, dtype=float))
    ratio = np.full(volume.shape, np.nan)
    defined = np.isfinite(volume) & (volume > 0) & np.isfinite(cavity) & (cavity > 0)
    np.divide(volume, cavity, out=ratio, where=defined)
    return ratio


def c4_scalar(value):
    return float(value) if np.isfinite(value) else UNDEFINED


def c4_spread(values, prefix):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {f"{prefix}_n_defined": len(finite),
            f"{prefix}_span": float(np.ptp(finite)) if len(finite) else UNDEFINED,
            f"{prefix}_sd": float(np.std(finite, ddof=0)) if len(finite) else UNDEFINED}


def c4_point_metrics(y, pred):
    pred = np.atleast_2d(pred)
    if not len(y):
        return {"r2": UNDEFINED, **dual(UNDEFINED, "mae"), **dual(UNDEFINED, "rmse"),
                **dual(UNDEFINED, "bias_pred_minus_obs", signed=True)}
    error = pred - y
    return {"r2": mean_defined(r2_vector(y, pred)),
            **dual(float(np.mean(np.abs(error))), "mae"),
            **dual(float(np.mean(np.sqrt(np.mean(error**2, axis=1)))), "rmse"),
            **dual(float(np.mean(error)), "bias_pred_minus_obs", signed=True)}


def c4_physics(y, pred, host_groups):
    # Murphy quantities use the five-seed ensemble; point scores above average seed scores.
    ensemble = np.mean(pred, axis=0)
    if not len(y):
        return {}
    var_y = float(np.var(y))
    var_p = float(np.var(ensemble))
    covariance = float(np.mean((y - y.mean()) * (ensemble - ensemble.mean())))
    bias = float(np.mean(ensemble - y))
    spread_penalty = (math.sqrt(var_p) - math.sqrt(var_y))**2
    association_penalty = 2.0 * (math.sqrt(var_p * var_y) - covariance)
    within, host_biases, counts = [], [], []
    for host in np.unique(host_groups):
        take = host_groups == host
        yt, pt = y[take], ensemble[take]
        host_biases.append(float(np.mean(pt - yt)))
        counts.append(int(take.sum()))
        if len(yt) >= 3 and np.ptp(yt) > 0 and np.ptp(pt) > 0:
            yr, pr = stats.rankdata(yt), stats.rankdata(pt)
            within.append(float(np.corrcoef(yr, pr)[0, 1]))
    counts = np.asarray(counts)
    offsets = np.asarray(host_biases)
    between = float(np.average((offsets - bias)**2, weights=counts))
    result = {"physics_prediction_estimator": "five_seed_prediction_ensemble",
              "within_host_spearman_equal_host_mean": mean_defined(within),
              "n_hosts_rank_defined": len(within), "n_hosts": len(counts),
              **dual(float(np.std(offsets, ddof=0)), "between_host_offset_sd"),
              **dual(float(np.sqrt(between)), "between_host_centered_offset_rms"),
              "between_host_offset_definition": "host_mean_prediction_minus_observation; centered_RMS_measurement_weighted",
              "murphy_mean_bias_squared_log10_Ka2": bias**2,
              "murphy_spread_mismatch_log10_Ka2": spread_penalty,
              "murphy_association_penalty_log10_Ka2": association_penalty,
              "murphy_mse_log10_Ka2": float(np.mean((ensemble - y)**2)),
              "murphy_decomposition_status": "defined" if var_y > 1e-12 else "undefined_constant_observations"}
    for name in ("mean_bias_squared", "spread_mismatch", "association_penalty", "mse"):
        result[f"murphy_{name}_kcal_mol2"] = result[f"murphy_{name}_log10_Ka2"] * KCAL_PER_LOG10**2
    for name, val in (("mean_bias", bias**2), ("spread_mismatch", spread_penalty),
                      ("association", association_penalty)):
        result[f"murphy_{name}_skill_penalty"] = val / var_y if var_y > 1e-12 else UNDEFINED
    result["murphy_reconstructed_ensemble_r2"] = (
        1.0 - (bias**2 + spread_penalty + association_penalty) / var_y if var_y > 1e-12 else UNDEFINED)
    return result


def c4_make_cohort(bench, scope, name, train, ids, pred, external_sim=None):
    external = scope == "external_ITC"
    source = bench.ext if external else bench.cond
    frame = source.iloc[ids].reset_index(drop=True)
    guests = (frame.stereo_agnostic_op_guest_smiles.to_numpy() if external else bench.cg[ids])
    hosts = frame.canonical_host_sha256.to_numpy() if external else bench.ch[ids]
    unique = np.unique(guests)
    first = np.array([np.flatnonzero(guests == g)[0] for g in unique], dtype=int)
    reps = ids[first] if external else bench.gi[ids[first]]
    sim = external_sim if external else bench.data["GuestSim"]
    cavity = (bench.geometry.host_cavity_ext if external else bench.geometry.host_cavity)[ids]
    volume = (bench.geometry.guest_volume_ext if external else bench.geometry.guest_volume)[ids]
    return {"scope": scope, "cohort": name, "train_regime": train, "ids": np.asarray(ids),
            "frame": frame, "y": (bench.y_ext if external else bench.y)[ids], "pred": pred,
            "guest_groups": guests, "host_groups": hosts, "unique_guests": unique,
            "guest_rows": {g: np.flatnonzero(guests == g) for g in unique},
            "distances": 1.0 - sim[np.ix_(reps, reps)], "volume": np.asarray(volume),
            "cavity": np.asarray(cavity), "packing": c4_ratio(volume, cavity),
            "chemistry": [c4_guest_chemistry(s) for s in frame.guest_smiles]}


def c4_draws(cohort, k, seed_base, seed_step, designs=("fp_maximin",)):
    # Preserve proto3's RNG order: all Maximin draws, then all random draws, for each k.
    guests = cohort["unique_guests"]
    if len(guests) <= k:
        return
    rng = np.random.default_rng(seed_base + k * seed_step)
    for design in designs:
        for draw in range(1500):
            chosen = (p3.select_guests_maximin(k, guests, cohort["distances"], rng)
                      if design == "fp_maximin" else rng.choice(guests, size=k, replace=False))
            cal = np.array([rng.choice(cohort["guest_rows"][g]) for g in chosen], dtype=int)
            ev = np.flatnonzero(~np.isin(cohort["guest_groups"], chosen))
            yield design, draw, chosen, cal, ev


def c4_panel_metrics(cohort, cal):
    chemistry = [cohort["chemistry"][i] for i in cal]
    spread = {"n_charge_classes": len({c["charge_class"] for c in chemistry}),
              "n_scaffold_classes": len({c["scaffold_class"] for c in chemistry}),
              **c4_spread(cohort["volume"][cal], "guest_volume_A3"),
              **c4_spread([c["MolLogP"] for c in chemistry], "MolLogP"),
              **c4_spread(cohort["packing"][cal], "ringband_vol_ratio_proxy")}
    spread["n_closed_cavity_rows"] = int(np.sum(np.isfinite(cohort["cavity"][cal]) & (cohort["cavity"][cal] <= 0)))
    spread["n_unavailable_cavity_rows"] = int(np.sum(~np.isfinite(cohort["cavity"][cal])))
    for name, val in (("experimental_deltaG_span", np.ptp(cohort["y"][cal])),
                      ("experimental_deltaG_sd", np.std(cohort["y"][cal], ddof=0))):
        spread.update(dual(float(val), name))
    return spread


def c4_summarize_draws(draws, common):
    result = {**common, "record_type": "summary", "n_draws": len(draws),
              "aggregation": "median_of_draw_five_seed_mean", "status": "evaluated" if draws else "insufficient_guest_groups"}
    keys = sorted({key for row in draws for key, value in row.items()
                   if isinstance(value, (int, float, np.integer, np.floating)) or value == UNDEFINED})
    for key in keys:
        vals = np.array([r.get(key, np.nan) if not isinstance(r.get(key), str) else np.nan for r in draws], dtype=float)
        finite = vals[np.isfinite(vals)]
        result[key] = quantile_defined(finite, .5)
        result[f"{key}_p025"] = quantile_defined(finite, .025)
        result[f"{key}_p975"] = quantile_defined(finite, .975)
        result[f"{key}_n_draws_defined"] = len(finite)
    return result


def c4_mechanism(cohort, seed_base, seed_step):
    rows = []
    common = {k: cohort[k] for k in ("scope", "cohort", "train_regime")}
    common.update({"model": "Naive_50_50", "estimator": "ridge_slope1_lambda2",
                   "cohort_denominator": len(cohort["y"]), "n_guest_groups": len(cohort["unique_guests"]),
                   "packing_definition": "guest_Boltzmann5_volume/host_near_axis_open_cylinder; raw_unimputed",
                   "experimental_diversity_role": "retrospective_panel_description_not_selection_input"})
    for k in (5, 10):
        by_design = {"fp_maximin": [], "random": []}
        for design, draw, chosen, cal, ev in c4_draws(cohort, k, seed_base, seed_step, tuple(by_design)):
            adjusted = p3.fit_apply_ridge_slope1(cohort["pred"][:, cal], cohort["y"][cal], cohort["pred"][:, ev])
            raw = c4_point_metrics(cohort["y"][ev], cohort["pred"][:, ev])
            performance = c4_point_metrics(cohort["y"][ev], adjusted)
            row = {**common, "record_type": "draw", "design": design, "k_labels": k, "draw_id": draw,
                   "n_eval": len(ev), "n_calibration_labels": len(cal),
                   "selected_guest_groups_json": encode_array(chosen),
                   "calibration_row_ids_json": encode_array(cohort["ids"][cal]),
                   "guest_disjoint_eval": True, **c4_panel_metrics(cohort, cal), **performance,
                   "raw_r2_same_eval": raw["r2"],
                   **dual(raw["mae_log10_Ka"], "raw_mae_same_eval")}
            row["delta_r2_calibrated_minus_raw"] = (performance["r2"] - raw["r2"]
                if isinstance(performance["r2"], (int, float)) and isinstance(raw["r2"], (int, float)) else UNDEFINED)
            row.update(dual(performance["mae_log10_Ka"] - raw["mae_log10_Ka"], "delta_mae_calibrated_minus_raw"))
            by_design[design].append(row)
            rows.append(row)
        for design, draws in by_design.items():
            rows.append(c4_summarize_draws(draws, {**common, "design": design, "k_labels": k}))
            metrics = ["n_charge_classes", "n_scaffold_classes", "guest_volume_A3_span", "guest_volume_A3_sd",
                       "MolLogP_span", "MolLogP_sd", "ringband_vol_ratio_proxy_span", "ringband_vol_ratio_proxy_sd",
                       "experimental_deltaG_span_kcal_mol", "experimental_deltaG_sd_kcal_mol"]
            for metric in metrics:
                for target in ("r2", "mae_kcal_mol", "delta_r2_calibrated_minus_raw", "delta_mae_calibrated_minus_raw_kcal_mol"):
                    pairs = [(r[metric], r[target]) for r in draws
                             if isinstance(r[metric], (int, float)) and isinstance(r[target], (int, float))]
                    xy = np.asarray(pairs, dtype=float).reshape(-1, 2)
                    valid = len(xy) >= 3 and np.ptp(xy[:, 0]) > 0 and np.ptp(xy[:, 1]) > 0
                    rows.append({**common, "record_type": "diversity_performance_correlation", "design": design,
                                 "k_labels": k, "diversity_metric": metric, "performance_metric": target,
                                 "n_draws_defined": len(xy), "status": "defined" if valid else "undefined_insufficient_or_constant",
                                 "pearson": float(stats.pearsonr(xy[:, 0], xy[:, 1]).statistic) if valid else UNDEFINED,
                                 "spearman": float(stats.spearmanr(xy[:, 0], xy[:, 1]).statistic) if valid else UNDEFINED})
        maximin, random = by_design["fp_maximin"], by_design["random"]
        for metric in ("r2", "mae_log10_Ka", "mae_kcal_mol", "n_charge_classes", "n_scaffold_classes",
                       "guest_volume_A3_span", "MolLogP_span", "ringband_vol_ratio_proxy_span", "experimental_deltaG_span_kcal_mol"):
            delta = [a[metric] - b[metric] for a, b in zip(maximin, random, strict=True)
                     if isinstance(a[metric], (int, float)) and isinstance(b[metric], (int, float))]
            rows.append({**common, "record_type": "paired_design_difference", "k_labels": k,
                         "difference": "maximin_minus_random_same_draw_index", "metric": metric,
                         "n_paired_draws_defined": len(delta), "median_difference": quantile_defined(delta, .5),
                         "difference_p025": quantile_defined(delta, .025), "difference_p975": quantile_defined(delta, .975),
                         "uncertainty_definition": "paired_draw_distribution_not_confidence_interval"})
    return rows


def c4_domain(cohort, seed_base, seed_step):
    y, pred = cohort["y"], cohort["pred"]
    preorg = [c4_preorganization(s) for s in cohort["frame"].host_smiles]
    host_first = np.array([np.flatnonzero(cohort["host_groups"] == h)[0] for h in np.unique(cohort["host_groups"])])
    common = {k: cohort[k] for k in ("scope", "cohort", "train_regime")}
    common.update({"model": "Naive_50_50", "cohort_denominator": len(y),
                   "n_guest_groups": len(cohort["unique_guests"]),
                   "preorganization_definition": "macrocycle_atom_fraction_minus_nonring_rotatable_bond_fraction; graph_proxy_not_entropy",
                   "packing_definition": "raw_guest_volume/near_axis_open_cylinder_not_experimental_cavity",
                   "n_positive_cavity_rows": int(np.sum(np.isfinite(cohort["cavity"]) & (cohort["cavity"] > 0))),
                   "n_closed_cavity_rows": int(np.sum(np.isfinite(cohort["cavity"]) & (cohort["cavity"] <= 0))),
                   "n_unavailable_cavity_rows": int(np.sum(~np.isfinite(cohort["cavity"]))),
                   **c4_spread(cohort["packing"], "ringband_vol_ratio_proxy")})
    for key in ("macrocyclic_ring_atom_fraction", "rotatable_nonring_bond_fraction", "preorganization_graph_index"):
        common[f"{key}_equal_host_mean"] = float(np.mean([preorg[i][key] for i in host_first]))
    for name, value in (("experimental_deltaG_IQR", np.quantile(y, .75) - np.quantile(y, .25)),
                        ("experimental_deltaG_P95_minus_P05", np.quantile(y, .95) - np.quantile(y, .05))):
        common.update(dual(float(value), name))
    for charge in ("cationic", "neutral", "anionic"):
        common[f"n_{charge}_guest_rows"] = sum(c["charge_class"] == charge for c in cohort["chemistry"])
    rows = [{**common, "record_type": "summary", "calibration_state": "zero_shot", "k_labels": 0,
             "n_eval": len(y), "n_draws": 0, "aggregation": "five_seed_mean_for_scores_ensemble_for_physics",
             "status": "evaluated", **c4_point_metrics(y, pred), **c4_physics(y, pred, cohort["host_groups"])}]
    draws = []
    for _, _, _, cal, ev in c4_draws(cohort, 10, seed_base, seed_step):
        adjusted = p3.fit_apply_ridge_slope1(pred[:, cal], y[cal], pred[:, ev])
        draws.append({"n_eval": len(ev), **c4_point_metrics(y[ev], adjusted),
                      **c4_physics(y[ev], adjusted, cohort["host_groups"][ev])})
    rows.append(c4_summarize_draws(draws, {**common, "calibration_state": "k10_maximin_ridge_slope1",
                                         "k_labels": 10, "guest_disjoint_eval": True,
                                         "physics_prediction_estimator": "five_seed_prediction_ensemble"}))
    # Host-level rows distinguish a family-wide offset from loss of guest rank within a host.
    for host in np.unique(cohort["host_groups"]):
        take = cohort["host_groups"] == host
        i = np.flatnonzero(take)[0]
        rows.append({**{k: common[k] for k in ("scope", "cohort", "train_regime", "model")},
                     "record_type": "host_zero_shot", "host_group": host,
                     "host_smiles": cohort["frame"].host_smiles.iloc[i], "n_eval": int(take.sum()),
                     **preorg[i], **c4_point_metrics(y[take], pred[:, take]),
                     **c4_physics(y[take], pred[:, take], cohort["host_groups"][take])})
    return rows


def c4_probe_volume(smi, volume):
    if np.isfinite(volume):
        return float(volume), "retained_3d_volume", NOT_APPLICABLE
    # McGowan increments in cm^3/mol and one correction for each bond,
    # with explicit hydrogens. These elements cover the nominated kit.
    increments = {1: 8.71, 6: 16.35, 7: 14.39, 8: 12.43}
    reference = "https://discovery.ucl.ac.uk/id/eprint/10063631/1/c7nj02102j.pdf"
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    elements = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    if any(element not in increments for element in elements):
        return math.nan, UNDEFINED, NOT_APPLICABLE
    molar_volume = sum(increments[element] for element in elements) - 6.56 * mol.GetNumBonds()
    return molar_volume * 1e24 / 6.02214076e23, "McGowan_characteristic_volume", reference


def c4_kit(bench, cohort):
    import re

    # The supplier CAS identifies the purchase form, not the charged active fragment.
    # These twelve nominations precede Maximin selection and do not use affinity labels.
    nominations = [
        ("CCCC[NH3+]", "Butylamine (free base)", "109-73-9", "801539",
         "https://www.merckmillipore.com/INTL/en/product/Butylamine%2CMDA_CHEM-801539", 1),
        ("CCCCC[NH3+]", "Amylamine / pentylamine (free base)", "110-58-7", "W424201",
         "https://www.sigmaaldrich.com/US/en/product/aldrich/w424201", 1),
        ("CCCCCC[NH3+]", "Hexylamine (free base)", "111-26-2", "H1862",
         "https://www.tcichemicals.com/US/en/p/H1862", 1),
        ("CCCCCCC[NH3+]", "Heptylamine (free base)", "111-68-2", "081-00212",
         "https://labchem-wako.fujifilm.com/us/product/detail/W01W0108-0021.html", 1),
        ("CCCCCCCC[NH3+]", "Octylamine (free base)", "111-86-4", "74989",
         "https://www.sigmaaldrich.com/US/en/product/sial/74989", 1),
        ("C1CC(C1)O", "Cyclobutanol", "2919-23-5", "156434",
         "https://www.sigmaaldrich.com/US/en/substance/cyclobutanol72112919235", 0),
        ("C1CCC(C1)O", "Cyclopentanol", "96-41-3", "111525000",
         "https://www.thermofisher.com/order/catalog/product/jp/en/111525000", 0),
        ("C1CCCC(CC1)O", "Cycloheptanol", "502-41-0", "C0678",
         "https://www.tcichemicals.com/US/en/p/C0678", 0),
        ("C1CCCC(CCC1)O", "Cyclooctanol", "696-71-9", "802661",
         "https://www.sigmaaldrich.com/IE/en/product/mm/802661", 0),
        ("CCCC(=O)[O-]", "Sodium butyrate", "156-54-7", "303410",
         "https://www.sigmaaldrich.com/NF/en/product/aldrich/303410", -1),
        ("CCCCCC(=O)[O-]", "Sodium hexanoate", "10051-44-2", "H0112",
         "https://www.tcichemicals.com/GB/en/p/H0112", -1),
        ("c1ccc(cc1)C(=O)[O-]", "Sodium benzoate", "532-32-1", "109169",
         "https://www.sigmaaldrich.com/sds/sial/109169", -1),
    ]
    nominated = {active_smiles(s): {"purchase_form": name, "purchase_form_CAS": cas,
                  "supplier_product_code": code, "supplier_catalog_url": url, "charge_pH7_4": charge}
                 for s, name, cas, code, url, charge in nominations}
    candidates, exclusions = [], []
    for guest in cohort["unique_guests"]:
        eligible = []
        for i in cohort["guest_rows"][guest]:
            row = cohort["frame"].iloc[i]
            chem = cohort["chemistry"][i]
            name = str(row.guest_name).strip() if pd.notna(row.guest_name) else ""
            named = (len(name) >= 5 and sum(c.isalpha() for c in name) >= 4
                     and name.casefold() != str(row.guest_code).casefold()
                     and not re.search(r"\b(?:guest|compound|sampl)\b", name, flags=re.I))
            medium = bench.ext_cond.solvent_bucket.iloc[cohort["ids"][i]]
            simple = (chem["n_active_fragments"] == 1 and chem["n_covered_ionization_sites"] <= 1
                      and abs(chem["formal_charge_encoded"]) <= 1 and chem["n_heavy"] <= 30
                      and chem["n_HBD"] <= 2 and chem["n_HBA"] <= 3)
            if (chem["canonical_smiles"] in nominated and named and medium in ("water", "buffer")
                    and simple and str(row.stoichiometry) == "1:1"):
                eligible.append(i)
        if eligible:
            # A recorded beta-CD label is preferred; selection itself never reads affinity labels.
            i = min(eligible, key=lambda j: (host_label(cohort["frame"].host_name.iloc[j]) != "beta-CD", int(cohort["ids"][j])))
            candidates.append((guest, i))
        else:
            exclusions.append({"record_type": "candidate_exclusion", "guest_group": guest,
                               "status": "not_in_fixed_catalog_nominations_or_no_eligible_aqueous_1to1_record",
                               "commercial_availability": "unverified", "quantitative_water_solubility": "unavailable_in_archive"})
    common = {"cohort": cohort["cohort"], "scope": cohort["scope"], "train_regime": cohort["train_regime"],
              "model": "Naive_50_50", "n_candidate_guests": len(candidates),
              "n_prespecified_catalog_nominations": len(nominations),
              "candidate_rule": "fixed_12_catalog_nominations_exact_active_graph_join_plus_named_aqueous_1to1_single_site_screen",
              "candidate_rule_limit": "aqueous_assay_demonstrates_use_under_recorded_conditions_not_universal_solubility",
              "commercial_availability": "supplier_listing_verified_current_local_stock_not_checked",
              "catalog_verification_date": "2026-12-08", "quantitative_water_solubility": "not_required_for_selection_not_systematically_verified",
              "kit_status": "catalog_supported_candidate_panel_concentration_and_speciation_require_experimental_confirmation"}
    rows = [{**common, "record_type": "kit_status", "status": "ten_candidates_selected" if len(candidates) >= 10 else "insufficient_named_aqueous_candidates"}]
    if len(candidates) < 10:
        return rows + exclusions
    guests = np.array([g for g, _ in candidates])
    lookup = {g: i for g, i in candidates}
    take = [int(np.flatnonzero(cohort["unique_guests"] == g)[0]) for g in guests]
    selected = p3.select_guests_maximin(10, guests, cohort["distances"][np.ix_(take, take)], np.random.default_rng(CONFORMER_SEED))
    reference_cavity = {}
    for label in ("beta-CD", "CB[7]"):
        raw = sorted(set(bench.ext.loc[bench.ext.host_name.map(host_label).eq(label), "host_smiles"]))
        active = sorted({active_smiles(s) for s in raw})
        reference_cavity[label] = (bench.geometry.lookup_host(raw[0])["open_cavity_cylinder_A3"]
                                   if len(active) == 1 else np.nan)
    cal_rows = []
    for rank, guest in enumerate(selected, start=1):
        i = lookup[guest]
        cal_rows.append(i)
        chem = cohort["chemistry"][i]
        purchase = nominated[chem["canonical_smiles"]]
        source = cohort["frame"].iloc[i]
        volume, volume_basis, volume_reference = c4_probe_volume(chem["canonical_smiles"], cohort["volume"][i])
        kit_row = {**common, "record_type": "probe", "probe_rank_1_to_10": rank,
                   "chemical_name": source.guest_name, "name_provenance": "external_itc_harmonized.csv:guest_name",
                   "source_complex_id": source.complex_id, "source_reference": source.source_reference,
                   "source_row_index_208": int(cohort["ids"][i]), "guest_group": guest,
                   **{key: chem[key] for key in ("canonical_smiles", "molecular_formula", "formal_charge_encoded", "scaffold_class", "MolLogP")},
                   **purchase,
                   "charge_pH7_4_status": "heuristic_dominant_single_site_charge_not_measured_speciation",
                   "charge_pH7_4_rule": ("single_aliphatic_amine_pKa_window_9.5_to_10.5" if purchase["charge_pH7_4"] == 1
                                          else "single_carboxyl_pKa_window_4.2_to_4.8" if purchase["charge_pH7_4"] == -1
                                          else "neutral_aliphatic_alcohol_no_pH7.4_ionization_assumed"),
                   "charge_rule_provenance": "prespecified_C2_ION_RULES_for_amines_and_carboxyls; neutral_alcohol_assumption",
                   "purchase_to_assay_form_note": "free_base_or_sodium_salt_purchase_form_is_distinct_from_active_fragment; assay_buffer_sets_speciation",
                   "guest_volume_A3": c4_scalar(volume), "guest_volume_basis": volume_basis,
                   "guest_volume_reference": volume_reference, "recorded_measurement_pH": c4_scalar(float(source.pH)),
                   "selection_seed": CONFORMER_SEED, "selection_method": "deterministic_seeded_Morgan_radius2_1024_Maximin",
                   "packing_definition": f"{volume_basis}/near_axis_open_cylinder_estimate"}
        for label, suffix in (("beta-CD", "betaCD"), ("CB[7]", "CB7")):
            cavity = reference_cavity[label]
            kit_row[f"guest_to_ringband_cyl_vol_ratio_{suffix}"] = c4_scalar(c4_ratio(volume, cavity).item())
            kit_row[f"ringband_open_cyl_{suffix}_A3"] = c4_scalar(cavity)
            kit_row[f"ringband_open_cyl_{suffix}_status"] = ("unavailable_or_ambiguous_host_identity" if not np.isfinite(cavity)
                                                  else "closed_cylinder" if cavity <= 0 else "positive_geometric_proxy")
        rows.append(kit_row)
        cal = np.asarray(cal_rows, dtype=int)
        ev = np.flatnonzero(~np.isin(cohort["guest_groups"], selected[:rank]))
        adjusted = p3.fit_apply_ridge_slope1(cohort["pred"][:, cal], cohort["y"][cal], cohort["pred"][:, ev])
        rows.append({**common, "record_type": "calibration_curve", "k_labels": rank,
                     "n_eval": len(ev), "n_remaining_guest_groups": len(np.unique(cohort["guest_groups"][ev])),
                     "guest_disjoint_eval": True, "calibration_row_ids_json": encode_array(cohort["ids"][cal]),
                     "selected_guest_groups_json": encode_array(selected[:rank]),
                     "status": "evaluated" if len(ev) else "undefined_no_unselected_guests",
                     **c4_point_metrics(cohort["y"][ev], adjusted)})
    rows.append({**common, "record_type": "calibration_curve", "k_labels": 0, "n_eval": len(cohort["y"]),
                 "status": "zero_shot_reference_different_denominator_than_each_calibrated_step",
                 **c4_point_metrics(cohort["y"], cohort["pred"])})
    return rows + exclusions


def run_c4(bench):
    if not hasattr(bench, "geometry"):
        bench.geometry = GeometryState(bench)
    log("C4. Frozen-prediction chemical diversity, candidate probe panel, and applicability boundaries")
    columns = ["fold_id", "row_index", "seed", "model", "y_true", "y_pred"]
    saved = pd.read_parquet(OUT / "conformal_family_preds.parquet", columns=columns,
                            filters=[("model", "==", "Naive_50_50")])
    internal = rows_to_folds(bench, saved)
    external = frozen_external_predictions(bench)
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in bench.ext.guest_smiles]
    external_sim = np.vstack([np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps), dtype=np.float32) for fp in fps])
    cohorts = []
    for fi, family in enumerate(p3.ALL_FAMILIES):
        fold = f"family_cold/{family}"
        sp = bench.by_fold[fold]
        cohort = c4_make_cohort(bench, "internal", fold, fold, sp["test"], internal[fold, "Naive_50_50"])
        cohorts.append((cohort, 20261206 + 10000 * fi, 100))
    cd_ids = next(ids for name, train, ids in bench.cohorts if name == "ext_ood_cyclodextrin_all_itc_71")
    cd = c4_make_cohort(bench, "external_ITC", "ext_ood_cyclodextrin_all_itc_71", NO_CD,
                        cd_ids, external[NO_CD, "Naive_50_50"][:, cd_ids], external_sim)
    cohorts.append((cd, 20261206, 1000))
    ext = bench.ext
    labels = ext.host_name.map(host_label).to_numpy()
    itc = ext.assay_technique.eq("ITC").to_numpy()
    classes = [
        ("CD_canonical", NO_CD, (ext.host_family.eq("cyclodextrin").to_numpy() & np.isin(labels, ["alpha-CD", "beta-CD", "gamma-CD"]))),
        ("CD_modified", NO_CD, (ext.host_family.eq("cyclodextrin").to_numpy() & ~np.isin(labels, ["alpha-CD", "beta-CD", "gamma-CD"]))),
        ("CB7", NO_CB, labels == "CB[7]"), ("CB8", NO_CB, labels == "CB[8]"),
        ("OA_TEMOA", FULL, np.isin(labels, ["OA", "TEMOA"])),
        ("WP6", FULL, labels == "WP6"), ("TrimerTrip_acyclic_clip", FULL, ext.host_code.eq("clip").to_numpy()),
    ]
    domain_rows = []
    for j, (name, train, mask) in enumerate(classes):
        ids = np.flatnonzero(itc & mask)
        if not len(ids):
            domain_rows.append({"record_type": "summary", "scope": "external_ITC", "cohort": name,
                                "train_regime": train, "status": "no_class_rows", "cohort_denominator": 0,
                                "r2": UNDEFINED, **dual(UNDEFINED, "mae")})
            continue
        cohort = c4_make_cohort(bench, "external_ITC", name, train, ids,
                               external[train, "Naive_50_50"][:, ids], external_sim)
        cohorts.append((cohort, 20361206 + 10000 * j, 1000))
    internal_cd = next(c for c, _, _ in cohorts if c["cohort"] == "family_cold/cyclodextrin")
    if len(internal_cd["y"]) != 352 or len(cd["y"]) != 71:
        raise ValueError("C4 cyclodextrin denominators changed")
    mechanism = c4_mechanism(internal_cd, 20261206, 100) + c4_mechanism(cd, 20261206, 1000)
    write_csv(OUT_NAMES["c4"], mechanism)
    write_csv(OUT_NAMES["kit"], c4_kit(bench, cd))
    for cohort, seed_base, seed_step in cohorts:
        domain_rows.extend(c4_domain(cohort, seed_base, seed_step))
    write_csv(OUT_NAMES["domain"], domain_rows)


def run_leakage_audit(bench):
    fold = "double_cold/seed_0"
    sp = bench.by_fold[fold]
    fit, test = sp["train"], sp["test"]
    poisoned = bench.y.copy()
    poisoned[test] += 1000.0
    changed = np.flatnonzero(poisoned != bench.y)
    if not np.array_equal(changed, test) or np.intersect1d(fit, test).size:
        raise AssertionError("Leakage audit did not isolate the outer test labels")
    models = [
        ("FM2026_GuestFormula_RF", "guest_formula", "c1"),
        ("ECFP_Chiral_RF", "ecfp_chiral", "c2"),
        (OPEN_MODEL, "open", "c3"),
    ]
    if "guest_formula" not in bench.features:
        bench.add_formula()
    if "ecfp_chiral" not in bench.features:
        add_chiral_features(bench)
    if not hasattr(bench, "geometry"):
        saved = pd.read_csv(OUT / AUDIT_GEOMETRY, keep_default_na=False, dtype=str)
        bench.geometry = GeometryState(bench, saved.to_dict("records"), archived_audit=True)
    checks = {}
    for model, kind, output in models:
        original = resume_fit_rows(OUT_NAMES[output], "fold")[(fold, model)]
        base = np.asarray(json.loads(original["seed_predictions_log10_Ka"]), dtype="<f8")
        config, _, refit, _ = fit_fold(bench, model, kind, poisoned, fit, test, sp["regime"])
        refit = np.asarray(refit, dtype="<f8")
        if base.shape != refit.shape or not np.isfinite(base).all():
            raise AssertionError(f"Audit baseline missing predictions for {model}")
        diff = np.max(np.abs(base - refit), axis=1)
        model_check = {
            "max_abs_diff": float(diff.max()),
            "seed_max_abs_diff": diff.tolist(),
            "bitwise_predictions_equal": base.tobytes() == refit.tobytes(),
            "selected_hyperparameters_equal": json.loads(original["selected_config"]) == config,
            "original_hyperparameters": json.loads(original["selected_config"]),
            "poisoned_hyperparameters": config,
        }
        checks[model] = model_check
        log(f"Label poisoning {model}: {model_check['max_abs_diff']:.17g} max absolute difference")
    passed = all(check["max_abs_diff"] == 0.0 and check["bitwise_predictions_equal"]
                 and check["selected_hyperparameters_equal"] for check in checks.values())
    result = {
        "status": "PASS" if passed else "ISSUES",
        "fold_id": fold,
        "poison_added_to_outer_test_log10_Ka": 1000.0,
        "n_train": len(fit),
        "n_test": len(test),
        "inner_k": INNER_K,
        "seeds": SEEDS,
        "max_abs_diff": max(value["max_abs_diff"] for value in checks.values()),
        "models": checks,
    }
    path = OUT / OUT_NAMES["leakage"]
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not passed:
        raise AssertionError(f"Failed leakage tests, see {path.name}")
    return result


def verify_results(bench, audit):
    audit_models = {"FM2026_GuestFormula_RF", "ECFP_Chiral_RF", OPEN_MODEL}
    if (audit.get("status") != "PASS" or audit.get("max_abs_diff") != 0.0
            or audit.get("poison_added_to_outer_test_log10_Ka") != 1000.0
            or audit.get("fold_id") != "double_cold/seed_0"
            or set(audit.get("models", {})) != audit_models
            or any(not (row["max_abs_diff"] == 0.0 and row["bitwise_predictions_equal"]
                        and row["selected_hyperparameters_equal"]) for row in audit["models"].values())):
        raise ValueError("The three-model leakage audit did not verify exact agreement")
    frames = {}
    absent = {"", "nan", "-nan", "+nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
    for key, name in OUT_NAMES.items():
        if not name.endswith(".csv"):
            continue
        frame = pd.read_csv(OUT / name, keep_default_na=False, dtype=str)
        if frame.empty or frame.isna().any().any() or any(
            frame[col].str.strip().str.lower().isin(absent).any() for col in frame
        ):
            raise ValueError(f"Empty table or missing/nonfinite cell in {name}")
        frames[key] = frame

    def finite_metrics(rows, columns, name):
        if rows.empty or any(not np.isfinite(
            pd.to_numeric(rows[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
        ).all() for col in columns):
            raise ValueError(f"Missing required metrics for {name}")

    metrics = ["r2", "mae_log10_Ka", "mae_kcal_mol", "rmse_log10_Ka", "rmse_kcal_mol"]
    for key, models, regimes in [("c1", FORMULA_MODELS, INTERNAL_COUNTS),
                                  ("c2", CHIRAL_MODELS, COLD_REGIMES),
                                  ("c3", [OPEN_MODEL], INTERNAL_COUNTS)]:
        frame = frames[key]
        fitting = frame[frame.record_type.eq("fold") & frame.model.isin(models)]
        expected = {(s["fold_id"], m) for s in bench.splits if s["regime"] in regimes for m in models}
        if len(fitting) != len(expected) or set(zip(fitting.fold_id, fitting.model)) != expected:
            raise ValueError(f"Incomplete outer-fold coverage in {key}")
        for row in fitting.itertuples():
            split = bench.by_fold[row.fold_id]
            preds = np.asarray(json.loads(row.seed_predictions_log10_Ka))
            if (float(row.n_eval) != len(split["test"]) or float(row.n_train) != len(split["train"])
                    or preds.shape != (len(SEEDS), len(split["test"])) or not np.isfinite(preds).all()):
                raise ValueError(f"Invalid outer-fold predictions in {key}/{row.fold_id}/{row.model}")
        pooled_rows = frame[frame.record_type.eq("pooled") & frame.model.isin(models)]
        if key == "c2":
            pooled_rows = pooled_rows[pooled_rows.stratum.eq("all_outer_test")]
        for regime in regimes:
            rows = pooled_rows[pooled_rows.regime.eq(regime)]
            if set(rows.model) != set(models) or not rows.n_eval.astype(float).eq(INTERNAL_COUNTS[regime]).all():
                raise ValueError(f"Pooled denominator mismatch in {key}/{regime}")
        finite_metrics(pooled_rows, metrics, key)

    for key, models in [("c1_external", FORMULA_MODELS), ("c2", CHIRAL_MODELS), ("c3_external", [OPEN_MODEL])]:
        frame = frames[key]
        for cohort, train, indices in bench.cohorts:
            rows = frame[frame.record_type.eq("cohort") & frame.external_cohort.eq(cohort)
                         & frame.train_regime.eq(train) & frame.model.isin(models)]
            if len(rows) != len(models) or not rows.n_eval.astype(float).eq(len(indices)).all():
                raise ValueError(f"External denominator mismatch in {key}/{cohort}")
            if len(indices) >= 2 and np.ptp(bench.y_ext[indices]) > 0:
                finite_metrics(rows, metrics, f"{key}/{cohort}")

    shap = frames["shap"]
    holdout = shap[shap.record_type.eq("baseline") & shap.train_regime.eq(NO_CD) & shap.seed.eq("five_seed_mean")]
    if dict(zip(holdout.scope, holdout.n_eval.astype(float))) != {
        "internal_family_cold": 352, "external_ITC": 71,
    }:
        raise ValueError("TreeSHAP cyclodextrin support differs from 352/71")
    finite_metrics(holdout, ["bias_pred_minus_obs_log10_Ka", "bias_pred_minus_obs_kcal_mol"], "C1 TreeSHAP")

    boot = frames["c3_boot"]
    if len(boot) != 15 or not boot.B_requested.astype(float).eq(BOOT_DRAWS).all():
        raise ValueError("C3 paired-bootstrap coverage or draw count mismatch")
    finite_metrics(boot, ["delta_r2", "delta_r2_ci95_lo", "delta_r2_ci95_hi",
                          "delta_mae_log10_Ka", "delta_mae_kcal_mol"], "C3 Owen paired bootstrap")

    c4 = frames["c4"]
    draws = c4[c4.record_type.eq("draw")]
    group_sizes = draws.groupby(["cohort", "k_labels", "design"]).size()
    if len(group_sizes) != 8 or not group_sizes.eq(1500).all() or not draws.guest_disjoint_eval.eq("True").all():
        raise ValueError("C4 paired maximin/random draw coverage or guest-disjoint check failed")
    finite_metrics(draws, ["mae_log10_Ka", "mae_kcal_mol"], "C4 calibration draws")
    kit = frames["kit"]
    probes = kit[kit.record_type.eq("probe")]
    if len(probes) != 10 or set(probes.probe_rank_1_to_10.astype(float)) != set(range(1, 11)):
        raise ValueError(f"Expected ten independently named kit probes, got {len(probes)}")
    finite_metrics(probes, ["guest_volume_A3", "guest_to_ringband_cyl_vol_ratio_betaCD", "guest_to_ringband_cyl_vol_ratio_CB7", "charge_pH7_4"], "C4 kit probes")
    curve = kit[kit.record_type.eq("calibration_curve")]
    if set(curve.k_labels.astype(float)) != set(range(11)):
        raise ValueError("C4 kit calibration curve must cover k=0 to k=10")
    finite_metrics(curve, ["r2", "mae_log10_Ka", "mae_kcal_mol"], "C4 probe calibration curve")
    audit["verification"] = {
        "passed": True,
        "csv_rows": {OUT_NAMES[key]: len(frame) for key, frame in frames.items()},
        "missing_nonfinite_serialized_cells": 0,
        "internal_test_appearances": INTERNAL_COUNTS,
        "external_itc_measurements": len(bench.ordered_test),
        "external_cohort_measurements": {cohort: len(ids) for cohort, _, ids in bench.cohorts},
        "c4_draw_counts": {"cohort_design_k_cells": len(group_sizes), "draws_per_cell": 1500},
        "c4_probe_count": len(probes),
    }
    (OUT / OUT_NAMES["leakage"]).write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return frames


def report_table(frame, columns):
    def display(value):
        if value in (NOT_APPLICABLE, UNDEFINED):
            return "—"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value).replace("|", "\\|")
        return f"{int(number)}" if number.is_integer() else f"{number:.4f}"

    head = "| " + " | ".join(columns.values()) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(display(row[col]) for col in columns) + " |"
            for _, row in frame.iterrows()]
    return "\n".join([head, rule, *body]) if body else "No rows met the specified support."


def write_report(frames, audit):
    import importlib.metadata
    import platform

    c1 = frames["c1"]
    c1e = frames["c1_external"]
    shap = frames["shap"]
    c2 = frames["c2"]
    stereo = frames["chirality"]
    medium = frames["medium"]
    c3 = frames["c3"]
    c3e = frames["c3_external"]
    c4 = frames["c4"]
    kit = frames["kit"]
    domain = frames["domain"]
    metric_cols = {"n_eval": "Measurements", "r2": "R²", "mae_log10_Ka": "MAE (log₁₀ Kₐ)",
                   "mae_kcal_mol": "MAE (kcal/mol)", "rmse_log10_Ka": "RMSE (log₁₀ Kₐ)",
                   "rmse_kcal_mol": "RMSE (kcal/mol)"}
    performance = {"model": "Model", **metric_cols}
    cold = c1[c1.record_type.eq("pooled")]
    c4_summary = c4[c4.record_type.eq("summary")]
    pairs = stereo[stereo.record_type.eq("chirality_blind_floor") & stereo.unit.eq("measurement")]
    base = shap[shap.record_type.eq("baseline") & shap.seed.eq("five_seed_mean") & shap.train_regime.eq(NO_CD)]
    donor = shap[shap.record_type.eq("in_bag_donor") & shap.seed.eq("five_seed_mean") & shap.term.eq("cucurbituril")]
    dep_count = int(c3e.n_deposited_supported_itc_total.iloc[0])
    coverage = ", ".join(f"{regime} {count:,}" for regime, count in INTERNAL_COUNTS.items())
    versions = ", ".join(f"{p} {importlib.metadata.version(p)}"
                         for p in ("rdkit", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn"))
    parts = [
        "# Physical-organic diagnostics of supramolecular affinity transfer",
        "Changes in elemental composition, stereochemistry, medium, cavity geometry and host-specific "
        "affinity offsets challenge transfer. This prototype measures those effects under the frozen "
        "SupraBench and external ITC protocols.",
        f"The 35 outer folds used four task-matched inner splits and five refit seeds. Outer-test measurement "
        f"appearances were {coverage}. The external point evaluations used 178 ITC measurements on the frozen "
        f"208-row alignment. The free-energy scale is ΔG° = −{KCAL_PER_LOG10} log₁₀ Kₐ kcal/mol at 298.15 K. "
        "Signed errors on the two scales thus have opposite signs. Within-table dashes identify inapplicable or undefined quantities.",
        "New row-random fits use Proto2's shuffled row-random inner splits. Frozen Proto3 predictions "
        "keep their original host-grouped inner tuning for row-random outer folds.",
        "## C1. Composition and the cyclodextrin transfer offset",
        "Franks and Masson measured a controlled CB[7] ammonium series. Their shared head-group subtraction "
        "motivates the comparison with a whole-active-fragment formula and net-charge baseline across host families. "
        "[Franks and Masson, *Chemical Science* (2026)](https://pubs.rsc.org/en/content/articlehtml/2026/sc/d6sc00680a)",
        report_table(cold, {"regime": "Outer split", **performance}),
        report_table(c1e[c1e.record_type.eq("cohort")], {"external_cohort": "External ITC cohort", **performance}),
        "The exact path-dependent TreeSHAP terms sum to each forest prediction minus its expected value. "
        "The donor decomposition assigns each terminal value to the in-bag labels that supplied it. The "
        "cucurbituril contribution below combines leaf weight and the difference between its contribution "
        "and its weighted share of the observed cyclodextrin affinity.",
        report_table(base, {"scope": "Cyclodextrin holdout", "n_eval": "Measurements",
                            "bias_pred_minus_obs_log10_Ka": "Total signed affinity bias (log₁₀ Kₐ)",
                            "bias_pred_minus_obs_kcal_mol": "Total signed free-energy bias (kcal/mol)"}),
        report_table(donor, {"scope": "Cyclodextrin holdout", "leaf_weight_fraction": "CB leaf weight",
                             "bias_pred_minus_obs_log10_Ka": "CB contribution (log₁₀ Kₐ)",
                             "bias_pred_minus_obs_kcal_mol": "CB contribution (kcal/mol)"}),
        "## C2. Stereoisomers, ionization and medium",
        report_table(pairs, {"scope": "Dataset", "match_type": "Condition match", "host_class": "Host chirality",
                            "n_pairs": "Measurement pairs", "r2_ceiling": "Chirality-blind R² ceiling",
                            "mean_pair_abs_delta_log10_Ka": "Mean |Δ log₁₀ Kₐ|",
                            "mean_pair_abs_delta_kcal_mol": "Mean |ΔΔG°| (kcal/mol)"}),
        report_table(c2[c2.record_type.eq("pooled") & c2.stratum.eq("all_outer_test")],
                     {"regime": "Outer split", **performance}),
        report_table(medium[medium.record_type.eq("stratified_oof") & medium.regime.eq("double_cold")
                            & medium.stratum.isin(["water", "buffer", "aqueous_23_to_27_C", "outside_water_buffer"])],
                     {"stratum": "Medium", "model": "Model", "n_eval": "Measurements", "r2": "R²",
                      "mae_log10_Ka": "MAE (log₁₀ Kₐ)", "mae_kcal_mol": "MAE (kcal/mol)", "picp90": "90% PICP",
                      "mean_halfwidth90_log10_Ka": "Mean half-width (log₁₀ Kₐ)",
                      "mean_halfwidth90_kcal_mol": "Mean half-width (kcal/mol)"}),
        "Matched operational-parent differences are observational. The exact-condition subset controls the recorded "
        "medium, temperature and pH. Approximate ionization rules assign charge consistency at the recorded pH. "
        "Frozen external row-level interval widths were unavailable for the medium-stratified PICP calculation.",
        "## C3. Open-pore geometry and end-to-end transfer",
        f"Deposited starting coordinates with suitable molecular graph and geometry supported {dep_count}/178 "
        "ITC measurements. Deposited and open-pore models can be compared on that common support. Vacuum "
        "force-field ensembles estimate straight-axis clearance. The packing ratio divides guest occupied "
        "volume by a near-axis cylinder estimate. The geometry audit records closure, embedding support, "
        "optimization status, and reference diameter definitions.",
        report_table(c3[c3.record_type.isin(["pooled", "equal_block"])],
                     {"regime": "Outer split", "record_type": "Aggregation", **performance}),
        report_table(frames["c3_boot"], {"stratum": "Cohort", "aggregation": "Aggregation", "comparator": "Comparator",
                                        "delta_r2": "ΔR²", "delta_r2_ci95_lo": "95% lower", "delta_r2_ci95_hi": "95% upper",
                                        "delta_mae_log10_Ka": "ΔMAE (log₁₀ Kₐ)",
                                        "delta_mae_kcal_mol": "ΔMAE (kcal/mol)"}),
        report_table(c3e[c3e.record_type.eq("cohort") & c3e.model.isin([OPEN_MODEL, SDF_MODEL, OPEN_MODEL + "/deposited_matched_support"])],
                     {"external_cohort": "External ITC cohort", **performance}),
        "## C4. Chemical diversity and guest-disjoint calibration",
        "Each maximin/random comparison uses 1,500 paired selections at each budget. The unit-slope ridge "
        "uses calibration labels to estimate an offset. Experimental span is a retrospective descriptor "
        "of each selected panel. The calibration and evaluation sets are disjoint by guest group.",
        report_table(c4_summary, {"cohort": "Cyclodextrin cohort", "design": "Design", "k_labels": "Guests",
                                 "n_draws": "Draws", "n_charge_classes": "Charge classes", "n_scaffold_classes": "Scaffold classes",
                                 "r2": "Median R²", "mae_log10_Ka": "Median MAE (log₁₀ Kₐ)",
                                 "mae_kcal_mol": "Median MAE (kcal/mol)"}),
        report_table(kit[kit.record_type.eq("probe")], {"probe_rank_1_to_10": "Rank", "chemical_name": "Probe",
                     "molecular_formula": "Formula", "charge_pH7_4": "Charge at pH 7.4",
                     "scaffold_class": "Scaffold", "guest_volume_A3": "Guest volume (Å³)",
                     "guest_volume_basis": "Volume basis",
                     "guest_to_ringband_cyl_vol_ratio_betaCD": "β-CD packing", "guest_to_ringband_cyl_vol_ratio_CB7": "CB[7] packing"}),
        "Probe volume estimates use the geometry ledger where available. Cyclopentanol uses the "
        "McGowan characteristic volume. Each host denominator uses the near-axis cavity estimate. "
        "[McGowan atomic increments and bond correction](https://discovery.ucl.ac.uk/id/eprint/10063631/1/c7nj02102j.pdf)",
        report_table(kit[kit.record_type.eq("calibration_curve")], {"k_labels": "Calibration guests",
                     "n_eval": "Held-out measurements", "r2": "R²", "mae_log10_Ka": "MAE (log₁₀ Kₐ)",
                     "mae_kcal_mol": "MAE (kcal/mol)"}),
        report_table(domain[domain.record_type.eq("summary")],
                     {"cohort": "Family or external class", "calibration_state": "Calibration",
                      "n_eval": "Measurements", "r2": "R²", "mae_log10_Ka": "MAE (log₁₀ Kₐ)",
                      "mae_kcal_mol": "MAE (kcal/mol)"}),
        "## Main text and Supporting Information",
        "Use the guest-disjoint offset comparison and its within-host rank evidence together when discussing "
        "transfer across host families. The coincident holdout support matters for interpreting any rank or error change. "
        "Use the composition baselines and donor-weighted offset to quantify what a representation learns about "
        "chemistry and training-family exposure. The Supporting Information can carry the full stereochemical and "
        "medium strata, conformer provenance, matched-support geometry controls, and probe eligibility ledger.",
        "## Reproduction",
        f"Multi-core CPU execution used {JOBS} workers with Python {platform.python_version()}, {versions}. "
        f"On `{audit['fold_id']}` the three pipelines refit after adding +1000.0 log₁₀ Kₐ to "
        f"{audit['n_test']} outer-test labels. Predictions and selected hyperparameters reproduced exactly "
        f"with maximum absolute difference {audit['max_abs_diff']:.1f}.",
    ]
    (OUT / OUT_NAMES["report"]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main():
    global ROOT, INPUT, OUT, REV, SCRUB, JOBS
    parser = argparse.ArgumentParser(description="Fold-locked SupraBench chemistry experiments")
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parents[2], help="Repository root or archival workspace directory")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--stage", choices=["geometry", "formula", "shap", "chirality", "medium", "open", "c4", "audit", "verify", "all"],
                        default="all")
    parser.add_argument("--resume-completed", nargs="*", default=[],
                        choices=["medium", "c4", "formula", "shap", "open"])
    opts = parser.parse_args()
    if opts.jobs < 1:
        parser.error("--jobs must be positive")
    work = opts.work_dir.resolve()
    ROOT = work / ROOT.relative_to(ROOT.parents[1])
    INPUT, OUT = ROOT / "inputs", ROOT / "results"
    REV = work
    SCRUB = work
    p2.SCRUB_ROOT = SCRUB
    JOBS = opts.jobs
    log(f"Supramolecular chemistry runner on {os.name}; {JOBS} CPU workers; stage {opts.stage}")
    if opts.stage == "geometry":
        run_geometry()
        return
    bench = Benchmark()
    log(f"Frozen protocol aligned: {len(bench.splits)} outer folds and {len(bench.ordered_test)} external ITC rows")
    if opts.stage == "verify":
        audit = json.loads((OUT / OUT_NAMES["leakage"]).read_text(encoding="utf-8"))
        write_report(verify_results(bench, audit), audit)
        log("All proto4 CSV tables and the leakage audit passed verification read-back")
        return
    stages = {
        "medium": run_medium,
        "c4": run_c4,
        "formula": run_formula,
        "shap": run_shap,
        "open": run_open_pore,
        "chirality": run_chirality,
    }
    if opts.stage == "all":
        for name, run in stages.items():
            if name in opts.resume_completed:
                log(f"Restored completed stage {name}")
                continue
            log(f"Starting {name}")
            run(bench)
            log(f"Completed {name}")
    elif opts.stage != "audit":
        stages[opts.stage](bench)
        return
    audit = run_leakage_audit(bench)
    validated = verify_results(bench, audit)
    write_report(validated, audit)
    log("All proto4 CSV tables and the leakage audit passed verification read-back")


if __name__ == "__main__":
    main()
