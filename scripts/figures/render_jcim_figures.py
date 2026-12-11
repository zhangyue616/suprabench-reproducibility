#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Draw, rdFingerprintGenerator
from rdkit.Geometry import Point3D
from scipy import stats

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_ROOT = SCRIPT_DIR.parent
UPGRADE_ROOT = FIG_ROOT.parent
PAPER_ROOT = UPGRADE_ROOT.parent
OUT_DIR = FIG_ROOT / "out"
FIG1_RENDER_DIR = FIG_ROOT / "assets_3d_cache" / "3d_renders"
TOC_RENDER_DIR = FIG_ROOT / "assets_3d_cache" / "3d_renders_toc"
FIG2_RENDER_DIR = FIG_ROOT / "assets_3d_cache" / "3d_renders_fig2"
FIG5_RENDER_DIR = FIG_ROOT / "assets_3d_cache" / "3d_renders_fig5"
FIG7_RENDER_DIR = FIG_ROOT / "assets_3d_cache" / "3d_renders_fig7"
REPO_V2 = Path(__file__).resolve().parents[2]

PROTO_RES = Path(__file__).resolve().parents[2] / "results"
REPO_ROOT_REF = Path(__file__).resolve().parents[2]
BASE_RES = REPO_ROOT_REF / "02_compute" / "results"
CUR_DIR = Path(__file__).resolve().parents[2] / "curation"
SCRUB_DATA = Path(__file__).resolve().parents[2] / "data"
DISP_DIR = SCRUB_DATA / "figure_display"

MM = 1.0 / 25.4
DPI = 600
STD_W = 172.0
KCAL = 1.364247

INK = "#14203A"
MUTED = "#5C6B82"
RULE_COL = "#B8C3D4"
LIGHT_GRAY = "#EEF2F7"
BAND_GRAY = "#FFFFFF"
ZONE_TINT = "#F4F6FA"
FORBID_GRAY = "#E6EBF3"
ACCEPT_BG = "#E2F2EE"
GRID_GRAY = "#DDE4EE"
TRAIN_COL = "#AEBBD0"
TRAIN_LIGHT = "#D5DCE8"
VALID_COL = "#6B7C93"
GUEST_COL = "#F2B81F"
WHITE = "#FFFFFF"

C_BLEND = "#12264F"
C_DESC = "#1F5FA8"
C_3D = "#1B8A8F"
C_PROXY = "#7FB2E5"
C_ECFP = "#F2C14E"
C_AFP = "#E08A1E"
C_GINE = "#B4491C"
C_FM = "#AC78C2"
C_ACCENT = "#7A3552"
C_NULL = "#5F6F86"
AFP_TEXT = "#9A5B0B"

NULL_ORDER = [
    "sim_knn_tuned",
    "additive",
    "guest_only_RF",
    "host_only_RF",
    "cond_only_RF",
    "source_only_RF",
]

MODEL_LABEL = {
    "Naive_50_50": "50/50 Blend (RF+AFP)",
    "Inductive_OOD_Gate": "Similarity OOD Gate",
    "PAIR_RF": "Descriptor-RF (32D)",
    "3D_OpenPore_FullComp_RF": "3D Open-Pore RF (M=20)",
    "3D_DepositedSDF_FullComp_RF": "3D Deposited-SDF RF",
    "2D_PackingElecProxy_RF": "2D Packing-Elec Proxy RF",
    "3D_pair_RF": "Guest-Shape RF",
    "XGB_pair": "Descriptor-XGB",
    "LGBM_pair": "Descriptor-LGBM",
    "ECFP_RF": "ECFP-RF (2,048-bit)",
    "AttentiveFP": "AttentiveFP (GNN)",
    "GINE": "GINE (GNN)",
    "ChemBERTa2_MTR_FT": "ChemBERTa-2 MTR (FT)",
    "ChemBERTa2_MLM_FT": "ChemBERTa-2 MLM (FT)",
    "ChemBERTa2_MTR_RF": "ChemBERTa-2 MTR (RF)",
    "ChemBERTa2_MTR_Ridge": "ChemBERTa-2 MTR (Ridge)",
    "ChemBERTa2_MTR_MLP": "ChemBERTa-2 MTR (MLP)",
    "ChemBERTa2_MLM_Ridge": "ChemBERTa-2 MLM (Ridge)",
    "MoLFormer_XL_Ridge": "MoLFormer-XL (Ridge)",
    "MoLFormer_XL_MLP": "MoLFormer-XL (MLP)",
    "MoLFormer_XL_RF": "MoLFormer-XL (RF)",
    "UniMol_3D_Ridge": "Uni-Mol 3D (Ridge)",
    "UniMol_3D_MLP": "Uni-Mol 3D (MLP)",
    "UniMol_3D_RF": "Uni-Mol 3D (RF)",
    "FM2026_HostGuestFormula_RF": "Host+Guest Formula+T/pH",
    "FM2026_GuestFormula_RF": "Guest-Formula RF (FM26)",
    "sim_knn_tuned": "Tuned similarity k-NN",
    "sim_knn_k5": "Similarity k-NN (k=5)",
    "additive": "Additive partner RF",
    "guest_only_RF": "Guest-only RF",
    "host_only_RF": "Host-only RF",
    "cond_only_RF": "Condition-source RF",
    "source_only_RF": "Source-only RF",
}

MODEL_STYLE: dict[str, tuple[str, str, bool, str]] = {
    "Naive_50_50": (C_BLEND, "P", True, "50/50 Blend (RF+AFP)"),
    "PAIR_RF": (C_DESC, "o", True, "Descriptor-RF"),
    "3D_OpenPore_FullComp_RF": (C_3D, "h", True, "3D open-pore RF"),
    "2D_PackingElecProxy_RF": (C_PROXY, "s", True, "2D packing proxy RF"),
    "XGB_pair": (C_DESC, "^", True, "Descriptor-XGB"),
    "ECFP_RF": (C_ECFP, "o", True, "ECFP-RF"),
    "AttentiveFP": (C_AFP, "v", True, "AttentiveFP"),
    "GINE": (C_GINE, "D", True, "GINE"),
    "MoLFormer_XL_Ridge": (C_FM, "s", True, "MoLFormer-XL"),
    "ChemBERTa2_MTR_RF": (C_FM, "o", True, "ChemBERTa-2 (RF)"),
    "ChemBERTa2_MTR_FT": (C_FM, "X", True, "ChemBERTa-2 (FT)"),
    "ChemBERTa2_MLM_FT": (C_FM, "X", True, "ChemBERTa-2 MLM (FT)"),
    "UniMol_3D_Ridge": (C_FM, "d", True, "Uni-Mol 3D"),
    "FM2026_HostGuestFormula_RF": (C_ACCENT, "D", True, "Host–guest formula RF"),
    "FM2026_GuestFormula_RF": (C_ACCENT, "d", False, "Guest formula RF"),
    "NULL_SHORTCUT": (C_NULL, "o", False, "Shortcut baselines"),
}

MODEL_GROUPS: list[tuple[str, str, list[str | None]]] = [
    ("2D/3D physical & blend", C_DESC, ["Naive_50_50", "PAIR_RF", "3D_OpenPore_FullComp_RF", "2D_PackingElecProxy_RF", "XGB_pair"]),
    ("ECFP & GNNs", AFP_TEXT, ["ECFP_RF", "AttentiveFP", "GINE"]),
    ("Foundation models", C_FM, ["MoLFormer_XL_Ridge", "ChemBERTa2_MTR_RF", None, "UniMol_3D_Ridge"]),
    ("Formula & shortcut nulls", C_ACCENT, ["FM2026_HostGuestFormula_RF", "FM2026_GuestFormula_RF", "NULL_SHORTCUT"]),
]

_DIV_ANCHORS = (
    (-1.0, (168 / 255.0, 66 / 255.0, 26 / 255.0)),
    (-0.5, (233 / 255.0, 162 / 255.0, 107 / 255.0)),
    (0.0, (246 / 255.0, 244 / 255.0, 240 / 255.0)),
    (0.5, (143 / 255.0, 179 / 255.0, 222 / 255.0)),
    (1.0, (31 / 255.0, 95 / 255.0, 168 / 255.0)),
)


def div_color_editorial(v: float, clamp: float = 1.0) -> tuple[float, float, float]:
    t = float(np.clip(v / clamp, -1.0, 1.0))
    for i in range(len(_DIV_ANCHORS) - 1):
        t0, c0 = _DIV_ANCHORS[i]
        t1, c1 = _DIV_ANCHORS[i + 1]
        if t <= t1 + 1e-12:
            u = 0.0 if t1 == t0 else float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
            return (
                c0[0] + u * (c1[0] - c0[0]),
                c0[1] + u * (c1[1] - c0[1]),
                c0[2] + u * (c1[2] - c0[2]),
            )
    return _DIV_ANCHORS[-1][1]


def draw_editorial_header_rule(ax, x: float, y_top: float, w: float, tint_h: float = 0.0) -> None:
    if tint_h > 0.0:
        ax.add_patch(Rectangle((x, y_top - tint_h), w, tint_h, fc=ZONE_TINT, ec="none", lw=0.0, zorder=0))
    yr = y_top - 0.5
    ax.plot([x, x + w], [yr, yr], color=RULE_COL, lw=0.5, solid_capstyle="butt", zorder=2)
    ax.plot([x, min(x + 5.2, x + w)], [yr, yr], color=INK, lw=0.75, solid_capstyle="butt", zorder=3)

RC_BASE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 7.0,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.50,
    "lines.linewidth": 0.75,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.unicode_minus": True,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.edgecolor": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def fmt(val: float, digits: int = 3, plus: bool = False) -> str:
    if pd.isna(val):
        return "n/a"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    spec = f"{'+' if plus else ''}.{digits}f"
    return format(val, spec).replace("-", "−")


def r2_std(y: np.ndarray, yp: np.ndarray) -> float:
    denom = float(np.sum((y - y.mean()) ** 2))
    if len(y) < 2 or denom <= 1e-12:
        return np.nan
    return 1.0 - float(np.sum((y - yp) ** 2)) / denom


def clean_ax(ax: plt.Axes, grid_axis: str = "x", zero_x: bool = False, zero_y: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["left"].set_linewidth(0.60)
    ax.spines["bottom"].set_linewidth(0.60)
    ax.tick_params(width=0.6, length=2.6, pad=2.4)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=GRID_GRAY, linewidth=0.45, zorder=0)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=GRID_GRAY, linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    if zero_x:
        ax.axvline(0.0, color=MUTED, linewidth=0.75, linestyle="-", zorder=1)
    if zero_y:
        ax.axhline(0.0, color=MUTED, linewidth=0.75, linestyle="-", zorder=1)


def panel_tag(fig: plt.Figure, x: float, y: float, letter: str, title: str = "") -> None:
    fig.text(x, y, letter, fontsize=9.6, weight="bold", ha="left", va="top", color=INK)
    if title:
        fig.text(x + 0.022, y - 0.001, title, fontsize=8.2, weight="bold", ha="left", va="top", color=INK)


def mol_to_rgba(
    smiles: str,
    size: tuple[int, int] = (460, 380),
    bond_w: float = 2.2,
    schlegel_3d: bool = False,
    no_atom_labels: bool = False,
    min_font: int = 20,
    max_font: int = 28,
    base_font: float | None = None,
) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    if schlegel_3d:
        ps = AllChem.ETKDGv3()
        ps.randomSeed = 42
        mh = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mh, ps)
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
        mol = Chem.RemoveHs(mh)
        pos = mol.GetConformer().GetPositions()
        pos -= pos.mean(0)
        _, _, vt = np.linalg.svd(pos, full_matrices=False)
        xyz = pos @ vt.T
        z_n = xyz[:, 2] / (np.max(np.abs(xyz[:, 2])) + 1e-9)
        xy = xyz[:, :2] * (1.0 + 0.52 * z_n[:, None]) * 2.5
        conf = mol.GetConformer()
        for idx_a in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(idx_a, Point3D(float(xy[idx_a, 0]), float(xy[idx_a, 1]), 0.0))
    else:
        Chem.rdDepictor.Compute2DCoords(mol)
    drawer = Draw.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = bond_w
    opts.clearBackground = False
    opts.padding = 0.06
    opts.minFontSize = min_font
    opts.maxFontSize = max_font
    if base_font is not None:
        opts.baseFontSize = base_font
    if no_atom_labels:
        opts.noAtomLabels = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    arr = np.asarray(img)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 10)
    if len(xs) and len(ys):
        pad = 6
        y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
        arr = arr[y0:y1, x0:x1]
    return arr


def place_mol(
    ax: plt.Axes,
    smiles: str,
    xy: tuple[float, float],
    zoom: float = 0.14,
    size: tuple[int, int] = (460, 380),
    bond_w: float = 2.2,
    schlegel_3d: bool = False,
    no_atom_labels: bool = False,
    min_font: int = 20,
    max_font: int = 28,
    base_font: float | None = None,
) -> None:
    arr = mol_to_rgba(
        smiles,
        size=size,
        bond_w=bond_w,
        schlegel_3d=schlegel_3d,
        no_atom_labels=no_atom_labels,
        min_font=min_font,
        max_font=max_font,
        base_font=base_font,
    )
    oi = OffsetImage(arr, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, xy, frameon=False, xycoords="data", box_alignment=(0.5, 0.5), zorder=5)
    ax.add_artist(ab)


def save_fig(fig: plt.Figure, stem: str, receipt: dict, out_dir: Path | None = None) -> None:
    target_dir = out_dir if out_dir is not None else OUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / f"{stem}.png"
    pdf_path = target_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=DPI, facecolor=WHITE, edgecolor="none")
    fig.savefig(pdf_path, dpi=DPI, facecolor=WHITE, edgecolor="none")
    w_in, h_in = fig.get_size_inches()
    plt.close(fig)
    with Image.open(png_path) as im:
        pw, ph = im.size
        dpi_info = im.info.get("dpi", (DPI, DPI))
    receipt[stem] = {
        "width_in": round(w_in, 4),
        "height_in": round(h_in, 4),
        "width_mm": round(w_in * 25.4, 2),
        "height_mm": round(h_in * 25.4, 2),
        "pixels": [pw, ph],
        "dpi": [round(float(dpi_info[0]), 1), round(float(dpi_info[1]), 1)],
        "png_bytes": png_path.stat().st_size,
        "pdf_bytes": pdf_path.stat().st_size,
    }
    print(f"[OK] {stem:12s}  {w_in:4.2f}x{h_in:4.2f} in ({w_in*25.4:5.1f}x{h_in*25.4:5.1f} mm, {pw}x{ph} px)", flush=True)


def load_host_smiles_lookup() -> dict[int, str]:
    hfa = pd.read_csv(CUR_DIR / "host_family_audit.tsv", sep="\t")
    return dict(zip(hfa["host_id"].astype(int), hfa["host_smiles"].astype(str)))


def compute_within_between_spearman_cd(pfam: pd.DataFrame) -> dict[str, tuple[float, float]]:
    clean_df = pd.read_csv(SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv")
    h_map = clean_df["host_smiles"].to_dict()
    cd_sub = pfam[pfam["family_display"] == "cyclodextrin"].copy()
    cd_sub["host_smi"] = cd_sub["row_index"].map(h_map)
    out = {}
    for m in cd_sub["model"].unique():
        bm_list, wm_list = [], []
        for s in range(5):
            g = cd_sub[(cd_sub["model"] == m) & (cd_sub["seed"] == s)].copy()
            if len(g) < 5 or np.std(g["y_pred"].values) < 1e-9:
                continue
            ry = stats.rankdata(g["y_true"].values) - 0.5 * (len(g) + 1)
            rp = stats.rankdata(g["y_pred"].values) - 0.5 * (len(g) + 1)
            denom = float(np.sqrt(np.sum(ry ** 2) * np.sum(rp ** 2)))
            if denom <= 1e-12:
                continue
            g["ry"] = ry
            g["rp"] = rp
            bm, wm = 0.0, 0.0
            for _, hg in g.groupby("host_smi"):
                my, mp = float(hg["ry"].mean()), float(hg["rp"].mean())
                bm += len(hg) * my * mp
                wm += float(np.sum((hg["ry"].values - my) * (hg["rp"].values - mp)))
            bm_list.append(bm / denom)
            wm_list.append(wm / denom)
        if bm_list:
            out[m] = (float(np.mean(bm_list)), float(np.mean(wm_list)))
    return out


def build_toc_graphic(receipt: dict, toc_render_dir: Path | None = None) -> None:
    W, H = 82.55, 44.45
    FS_BIG, FS_LABEL, FS_SUB = 8.0, 7.0, 6.0
    RULE = RULE_COL
    VAL = VALID_COL
    ORANGE_TXT = AFP_TEXT
    LW_THIN, LW_MED, LW_BOLD = 0.5, 0.75, 1.0

    X0_AX, SCALE_X, DG_MIN, DG_MAX = 2.00, 5.00, -12.5, 0.5
    X1_AX = X0_AX + SCALE_X * (DG_MAX - DG_MIN)

    def x_of(dg: float | np.ndarray) -> float | np.ndarray:
        return X0_AX + SCALE_X * (np.asarray(dg) - DG_MIN)

    def fmt_1d(v: float) -> str:
        s = f"{v:.1f}"
        return s.replace("-", "−")

    render_dir = Path(toc_render_dir) if toc_render_dir is not None else TOC_RENDER_DIR
    ren_receipt = json.loads((render_dir / "render_receipt.json").read_text(encoding="utf-8"))
    ren_items = {item["name"]: item for item in ren_receipt["items"]}

    pfam = pd.read_parquet(BASE_RES / "predictions_revised_family.parquet")
    cd_sub_rf = pfam[(pfam["fold_id"] == "family_cold/cyclodextrin") & (pfam["model"] == "PAIR_RF")]
    cd_sub_afp = pfam[(pfam["fold_id"] == "family_cold/cyclodextrin") & (pfam["model"] == "AttentiveFP")]
    cb_sub_rf = pfam[(pfam["fold_id"] == "family_cold/cucurbituril") & (pfam["model"] == "PAIR_RF")]

    cd_meas_df = cd_sub_rf.groupby("row_index", as_index=False)["y_true"].first().sort_values("row_index")
    cd_rf_df = cd_sub_rf.groupby("row_index", as_index=False)["y_pred"].mean().sort_values("row_index")
    cd_afp_df = cd_sub_afp.groupby("row_index", as_index=False)["y_pred"].mean().sort_values("row_index")
    cb_meas_df = cb_sub_rf.groupby("row_index", as_index=False)["y_true"].first()

    n_cd = int(len(cd_meas_df))
    n_cb = int(len(cb_meas_df))
    assert n_cd == 352 and n_cb == 733, f"Expected n_cd=352, n_cb=733; got {n_cd}, {n_cb}"
    assert np.array_equal(cd_meas_df["row_index"].to_numpy(), cd_rf_df["row_index"].to_numpy())
    assert np.array_equal(cd_meas_df["row_index"].to_numpy(), cd_afp_df["row_index"].to_numpy())

    dg_meas = -KCAL * cd_meas_df["y_true"].to_numpy()
    dg_rf = -KCAL * cd_rf_df["y_pred"].to_numpy()
    dg_afp = -KCAL * cd_afp_df["y_pred"].to_numpy()
    dg_cb = -KCAL * cb_meas_df["y_true"].to_numpy()

    for arr_name, arr_v in (("measured", dg_meas), ("forest", dg_rf), ("graph_net", dg_afp)):
        if float(arr_v.min()) < DG_MIN or float(arr_v.max()) > DG_MAX:
            raise ValueError(f"TOC {arr_name} ΔG° out of [{DG_MIN}, {DG_MAX}]: [{arr_v.min():.3f}, {arr_v.max():.3f}]")

    mean_meas = float(dg_meas.mean())
    mean_rf = float(dg_rf.mean())
    mean_afp = float(dg_afp.mean())
    mean_cb = float(dg_cb.mean())
    bias_rf = float((dg_rf - dg_meas).mean())
    bias_afp = float((dg_afp - dg_meas).mean())
    assert abs(mean_meas - (-3.71)) <= 0.01 and abs(mean_cb - (-7.01)) <= 0.01
    assert abs(bias_rf - (-3.36)) <= 0.01 and abs(bias_afp - (-0.29)) <= 0.01

    p4_shap = pd.read_csv(PROTO_RES / "supramolecular_chemistry" / "c1_treeshap_kcal_by_family.csv")
    lw_rows = p4_shap[
        (p4_shap["scope"] == "internal_family_cold")
        & (p4_shap["train_regime"] == "suprabench_no_cyclodextrin_2031")
        & (p4_shap["family"] == "cyclodextrin")
        & (p4_shap["seed"] == "five_seed_mean")
        & (p4_shap["record_type"] == "in_bag_donor")
        & (p4_shap["term"] == "cucurbituril")
    ]
    assert len(lw_rows) == 1, f"Expected 1 donor leaf-weight row, found {len(lw_rows)}"
    lw_frac = float(lw_rows["leaf_weight_fraction"].iloc[0])
    assert abs(lw_frac - 0.5944) <= 0.001, f"Unexpected leaf_weight_fraction: {lw_frac}"
    cb_leaf_pct = int(round(100.0 * lw_frac))

    p3_fs = pd.read_csv(PROTO_RES / "conformal_and_calibration" / "fewshot_maximin_summary.csv")
    fs_rows = p3_fs[
        (p3_fs["scope"] == "family_cold")
        & (p3_fs["cohort"] == "cyclodextrin")
        & (p3_fs["k_labels"] == 10)
        & (p3_fs["design"] == "fp_maximin")
        & (p3_fs["estimator"] == "ridge_slope1")
        & (p3_fs["model"] == "PAIR_RF")
    ]
    assert len(fs_rows) == 1, f"Expected 1 k=10 Maximin PAIR_RF row, found {len(fs_rows)}"
    tab_mae_log = float(fs_rows["mae_median_5seed_mean"].iloc[0])
    tab_n_guests = int(fs_rows["n_guest_groups"].iloc[0])
    k10_mae_kcal = KCAL * tab_mae_log

    clean_df = pd.read_csv(SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv")
    rows_cd = cd_meas_df["row_index"].to_numpy()
    g_smis = clean_df.loc[rows_cd, "guest_smiles"].map(
        lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True)
    ).to_numpy()
    guests = np.unique(g_smis)
    guest_rows = {g: np.flatnonzero(g_smis == g) for g in guests}
    gen_fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen_fp.GetFingerprint(Chem.MolFromSmiles(g)) for g in guests]
    n_g = len(guests)
    assert n_g == tab_n_guests == 213, f"Expected 213 guest groups, got {n_g} vs table {tab_n_guests}"
    dist_mat = np.zeros((n_g, n_g), dtype=float)
    for gi in range(n_g):
        dist_mat[gi] = 1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[gi], fps))
    preds_5 = np.vstack([cd_sub_rf[cd_sub_rf["seed"] == s].sort_values("row_index")["y_pred"].to_numpy() for s in range(5)])
    y_cd = cd_meas_df["y_true"].to_numpy()
    rng_cal = np.random.default_rng(20261206 + 10 * 100)
    post_biases = np.empty((1500, 5), dtype=float)
    post_maes = np.empty((1500, 5), dtype=float)
    for di in range(1500):
        chosen_idx = [int(rng_cal.integers(0, n_g))]
        min_d = dist_mat[chosen_idx[0]].copy()
        min_d[chosen_idx[0]] = -1.0
        for _ in range(1, 10):
            ties = np.flatnonzero(min_d >= np.max(min_d) - 1e-6)
            nxt = int(rng_cal.choice(ties))
            chosen_idx.append(nxt)
            min_d = np.minimum(min_d, dist_mat[nxt])
            min_d[chosen_idx] = -1.0
        chosen_g = guests[np.array(chosen_idx)]
        cal_ix = np.array([rng_cal.choice(guest_rows[g]) for g in chosen_g], dtype=np.int64)
        ev_ix = np.flatnonzero(~np.isin(g_smis, chosen_g))
        x_cal = preds_5[:, cal_ix]
        y_cal = y_cd[cal_ix]
        xm = np.mean(x_cal, axis=-1, keepdims=True)
        ym = float(np.mean(y_cal))
        dx = x_cal - xm
        dy = y_cal - ym
        beta = (np.sum(dx * dy, axis=-1, keepdims=True) + 2.0) / (np.sum(dx * dx, axis=-1, keepdims=True) + 2.0)
        adj = ym + beta * (preds_5[:, ev_ix] - xm)
        res_log = y_cd[ev_ix] - adj
        post_maes[di] = np.mean(np.abs(res_log), axis=1)
        post_biases[di] = np.mean(KCAL * res_log, axis=1)
    loop_mae_log = float(np.median(np.mean(post_maes, axis=1)))
    assert abs(loop_mae_log - tab_mae_log) <= 0.01, f"TOC Maximin MAE {loop_mae_log:.4f} != table {tab_mae_log:.4f}"
    post_k10_bias_kcal = float(np.median(np.mean(post_biases, axis=1)))

    rc_toc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    with plt.rc_context(rc_toc):
        fig = plt.figure(figsize=(3.25, 1.75))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        all_texts: list[matplotlib.text.Text] = []

        def T(
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            all_texts.append(txt)
            return txt

        def place_toc_bitmap(name: str, x_center: float, y_px0: int = 706) -> None:
            item = ren_items[name]
            if abs(float(item["px_per_A"]) - 24.0) > 0.05:
                raise ValueError(f"Expected 24.0 px/A for {name}, got {item['px_per_A']}")
            png_file = render_dir / item["png"]
            actual_sha = hashlib.sha256(png_file.read_bytes()).hexdigest()
            if actual_sha != item["png_sha256"]:
                raise ValueError(f"SHA-256 mismatch on {png_file}")
            with Image.open(png_file) as im:
                arr = np.asarray(im.convert("RGBA"))
            alpha = arr[:, :, 3]
            ys_a, xs_a = np.where(alpha > 0)
            ph, pw = alpha.shape
            min_m = min(int(xs_a.min()), int(pw - 1 - xs_a.max()), int(ys_a.min()), int(ph - 1 - ys_a.max()))
            if min_m < 8:
                raise ValueError(f"TOC 3D render {name} margin {min_m} px < 8 px")
            w_mm = pw * 25.4 / DPI
            h_mm = ph * 25.4 / DPI
            x0 = round((x_center - 0.5 * w_mm) * DPI / 25.4) * 25.4 / DPI
            y0 = y_px0 * 25.4 / DPI
            ax.imshow(arr, extent=(x0, x0 + w_mm, y0, y0 + h_mm), zorder=3, interpolation="lanczos", aspect="auto")
            ax.set_xlim(0.0, W)
            ax.set_ylim(0.0, H)

        x_cb = float(x_of(mean_cb))
        x_meas = float(x_of(mean_meas))
        x_afp = float(x_of(mean_afp))
        x_rf = float(x_of(mean_rf))
        x_resc = float(x_of(mean_meas + post_k10_bias_kcal))

        place_toc_bitmap("toc_cucurbituril", x_cb)
        place_toc_bitmap("toc_cyclodextrin", x_meas)

        for y_base in (24.50, 18.90, 13.30):
            ax.plot([X0_AX, X1_AX], [y_base, y_base], color=RULE, lw=LW_THIN, zorder=1, solid_capstyle="butt")

        BIN_KCAL = 0.064
        COL_MM = BIN_KCAL * SCALE_X
        DOT_DIAM_MM = 0.26
        bins_rows = [np.floor((arr_v - DG_MIN) / BIN_KCAL).astype(int) for arr_v in (dg_meas, dg_afp, dg_rf)]
        n_max = max(int(np.unique(b_idx, return_counts=True)[1].max()) for b_idx in bins_rows)
        pitch_y = min(0.37, 3.96 / max(n_max - 1, 1))
        if pitch_y < 0.26:
            raise ValueError(f"TOC dot-stack pitch {pitch_y:.3f} mm < 0.26 mm (Nmax={n_max})")

        dot_s = (DOT_DIAM_MM * 72.0 / 25.4) ** 2
        for y_base, b_idx, d_col in (
            (24.50, bins_rows[0], VAL),
            (18.90, bins_rows[1], C_AFP),
            (13.30, bins_rows[2], C_DESC),
        ):
            xs_pts, ys_pts = [], []
            for u_bin in np.unique(b_idx):
                cnt = int(np.sum(b_idx == u_bin))
                xc = X0_AX + (float(u_bin) + 0.5) * COL_MM
                for j in range(cnt):
                    xs_pts.append(xc)
                    ys_pts.append(y_base + 0.27 + j * pitch_y)
            ax.scatter(xs_pts, ys_pts, s=dot_s, fc=d_col, ec="none", lw=0.0, zorder=2)

        for xg in (x_cb, x_meas):
            ax.plot([xg, xg], [6.35, 30.30], color=INK, lw=LW_THIN, zorder=4, solid_capstyle="butt")

        _, afp_mk, _, _ = MODEL_STYLE["AttentiveFP"]
        _, rf_mk, _, _ = MODEL_STYLE["PAIR_RF"]
        ax.plot([x_afp], [18.90], marker=afp_mk, ms=3.2, mfc=C_AFP, mec=INK, mew=LW_THIN, ls="none", zorder=6)
        ax.plot([x_rf], [13.30], marker=rf_mk, ms=3.2, mfc=C_DESC, mec=INK, mew=LW_THIN, ls="none", zorder=6)

        ax.add_patch(
            FancyArrowPatch(
                (x_meas, 11.36),
                (x_rf, 11.36),
                arrowstyle="-|>",
                mutation_scale=5.5,
                lw=LW_BOLD,
                color=C_DESC,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (x_rf, 8.53),
                (x_resc, 8.53),
                arrowstyle="-|>",
                mutation_scale=5.0,
                lw=LW_MED,
                color=INK,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

        ax.plot([X0_AX, X1_AX], [6.35, 6.35], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
        for tick in (-12, -9, -6, -3, 0):
            xt = float(x_of(tick))
            ax.plot([xt, xt], [6.35, 5.65], color=INK, lw=LW_THIN, zorder=4, solid_capstyle="butt")
            T(xt, 3.75, str(tick).replace("-", "−"), FS_SUB, INK, ha="center")

        T(20.40, 39.00, "cucurbiturils", FS_LABEL, INK, weight="bold", ha="right")
        T(20.40, 36.30, "in training", FS_SUB, MUTED, ha="right")
        T(20.40, 33.80, f"mean {fmt_1d(mean_cb)}", FS_SUB, MUTED, ha="right")

        T(54.80, 39.00, "cyclodextrins", FS_LABEL, INK, weight="bold", ha="left")
        T(54.80, 36.30, "withheld", FS_SUB, MUTED, ha="left")
        T(54.80, 33.80, f"mean {fmt_1d(mean_meas)}", FS_SUB, MUTED, ha="left")

        T(68.80, 25.70, "measured", FS_LABEL, MUTED, weight="bold", ha="left")
        T(68.80, 21.80, "graph net", FS_LABEL, ORANGE_TXT, weight="bold", ha="left")
        T(68.80, 19.20, f"bias {fmt_1d(bias_afp)}", FS_SUB, ORANGE_TXT, ha="left")
        T(68.80, 14.50, "forest", FS_LABEL, C_DESC, weight="bold", ha="left")

        T(27.90, 10.60, f"{cb_leaf_pct}% cucurbituril leaf weight", FS_SUB, C_DESC, ha="right")
        T(47.20, 10.35, f"{fmt_1d(bias_rf)} kcal/mol", FS_BIG, C_DESC, weight="bold", ha="left")
        T(27.90, 7.65, "10 measured guests", FS_LABEL, INK, weight="bold", ha="right")
        T(47.20, 7.65, f"MAE {k10_mae_kcal:.1f} kcal/mol", FS_LABEL, INK, weight="bold", ha="left")

        T(34.50, 1.25, f"ΔG° of {n_cd} cyclodextrin complexes (kcal/mol)", FS_SUB, INK, ha="center")

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_data = ax.transData.inverted()
        for t_obj in all_texts:
            bb = t_obj.get_window_extent(renderer=renderer).transformed(inv_data)
            if bb.x0 < 0.8 or bb.x1 > W - 0.8 or bb.y0 < 0.4 or bb.y1 > H - 0.4:
                raise AssertionError(
                    f"TOC text '{t_obj.get_text()}' ({bb.x0:.2f}..{bb.x1:.2f}, {bb.y0:.2f}..{bb.y1:.2f}) too close to canvas edge (0..{W}, 0..{H})"
                )

        print(
            f"[TOC DATA] n={n_cd} | cb_mean={mean_cb:.2f} | cd_meas={mean_meas:.2f} | "
            f"afp_mean={mean_afp:.2f} (bias={bias_afp:.2f}) | rf_mean={mean_rf:.2f} (bias={bias_rf:.2f}) | "
            f"cb_leaf={cb_leaf_pct}% | post_k10_bias={post_k10_bias_kcal:.2f} | k10_mae={k10_mae_kcal:.2f} | "
            f"Nmax={n_max} pitch={pitch_y:.3f} mm",
            flush=True,
        )
        save_fig(fig, "TOC_Graphic", receipt)


def build_figure_1(receipt: dict, fig1_render_dir: Path | None = None) -> None:
    W, H = 172.0, 146.0
    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (3.0, 92.0, 166.0, 52.0),
        "b": (3.0, 49.0, 166.0, 41.0),
        "c": (3.0, 3.0, 68.0, 44.0),
        "d": (73.0, 3.0, 54.0, 44.0),
        "e": (129.0, 3.0, 40.0, 44.0),
    }
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 2.4, 7.4, 5.0
    FS_LETTER, FS_TITLE, FS_LABEL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    CARD_BG = WHITE
    RULE = RULE_COL
    TRAIN = TRAIN_COL
    TRAIN_L = TRAIN_LIGHT
    VAL = VALID_COL
    GUEST = GUEST_COL
    LW_THIN, LW_MED, LW_IQR = 0.5, 0.75, 1.0

    HERO_RECT = (5.0, 101.2, 41.6, 36.0)
    GX0, PITCH, CELL = 56.6, 13.9, 13.2
    Y0_DG, DMIN, DMAX, VH_DG = 96.0, -21.0, 1.0, 18.2

    PIT, CS, MAT_GAP = 1.75, 1.5, 0.8
    BX = [7.0 + 27.3 * i for i in range(6)]
    MAT_Y0 = 64.2

    COL_X = (5.6, 38.6)
    COL_MAX_X = (38.0, 70.4)
    GROUP_POS = (
        (COL_X[0], 37.2, 0),
        (COL_X[0], 16.5, 1),
        (COL_X[1], 37.2, 2),
        (COL_X[1], 16.5, 3),
    )

    DX, TW, TX, T_TEST_W = 75.4, 35.8, 114.0, 10.6
    PX0, PY0, PS = 153.4, 23.4, 12.6

    rc_fig1 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    render_dir = Path(fig1_render_dir) if fig1_render_dir is not None else FIG1_RENDER_DIR
    ren_receipt = json.loads((render_dir / "render_receipt.json").read_text(encoding="utf-8"))
    ren_items = {item["name"]: item for item in ren_receipt["items"]}

    clean = pd.read_csv(SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv")
    hfa = pd.read_csv(CUR_DIR / "host_family_audit.tsv", sep="\t")
    hfa_sub = hfa[["host_smiles", "canonical_key_sha256", "revised_family_label"]].drop_duplicates("host_smiles")
    df_a = clean.merge(hfa_sub, on="host_smiles", how="left")
    if df_a["revised_family_label"].isna().any() or df_a["canonical_key_sha256"].isna().any():
        raise ValueError("Unmapped host_smiles between suprabench_bap_clean_cond.csv and host_family_audit.tsv")
    df_a["dg"] = -KCAL * df_a["y"].astype(float)

    n_records = int(len(clean))
    n_hosts = int(hfa["canonical_key_sha256"].nunique())
    n_guests = int(clean["guest_smiles"].map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True)).nunique())
    n_hosts_by_fam = hfa.groupby("revised_family_label")["canonical_key_sha256"].nunique()

    fam_catalog = [
        ("Cucurbiturils", "cucurbituril", "fam_cucurbituril"),
        ("Calixarenes", "calixarene", "fam_calixarene"),
        ("Cyclodextrins", "cyclodextrin", "fam_cyclodextrin"),
        ("Cavitands", "cavitand", "fam_cavitand"),
        ("Pillararenes", "pillararene", "fam_pillararene"),
        ("Cyclophanes", "cyclophane", "fam_cyclophane"),
        ("Crown ethers", "crown ether", "fam_crown_ether"),
    ]
    fam_counts = df_a["revised_family_label"].value_counts()
    fam_ordered = sorted(fam_catalog, key=lambda item: -int(fam_counts[item[1]])) + [
        ("Other hosts", "miscellaneous hosts (n = 88)", None)
    ]

    isa = pd.read_csv(BASE_RES / "inner_support_audit.csv")
    fold_counts = isa.groupby("regime")["fold_id"].nunique()
    n_rr = int(fold_counts["row_random"])
    n_hc = int(fold_counts["host_cold"])
    n_gc = int(fold_counts["guest_cold"])
    n_dc = int(fold_counts["double_cold"])
    n_fam = int(fold_counts["family_cold"])
    n_outer_splits = int(isa["fold_id"].nunique())
    n_inner_folds = int(isa["inner_k"].nunique())

    fdc = pd.read_csv(REPO_V2 / "data" / "canonical_cpu" / "folds" / "folds_double_canonical.csv")
    b0 = fdc[fdc["fold_index"] == 0]
    h_kept = set(b0.loc[b0["role"] == "train", "canonical_host_sha256"])
    g_kept = set(b0.loc[b0["role"] == "train", "canonical_guest_sha256"])
    h_held = set(b0.loc[b0["role"] == "test", "canonical_host_sha256"])
    g_held = set(b0.loc[b0["role"] == "test", "canonical_guest_sha256"])
    nei_pairs = b0.loc[b0["role"] == "neither", ["canonical_host_sha256", "canonical_guest_sha256"]].drop_duplicates()
    propagating = True
    while propagating:
        propagating = False
        for h_sha, g_sha in nei_pairs.itertuples(index=False):
            if h_sha in h_kept and g_sha not in g_held:
                g_held.add(g_sha)
                propagating = True
            elif h_sha in h_held and g_sha not in g_kept:
                g_kept.add(g_sha)
                propagating = True
            if g_sha in g_kept and h_sha not in h_held:
                h_held.add(h_sha)
                propagating = True
            elif g_sha in g_held and h_sha not in h_kept:
                h_kept.add(h_sha)
                propagating = True
    pct_h = int(round(100.0 * len(h_held) / (len(h_held) + len(h_kept))))
    pct_g = int(round(100.0 * len(g_held) / (len(g_held) + len(g_kept))))

    ext_df = pd.read_csv(REPO_V2 / "data" / "external_itc" / "external_itc_harmonized.csv")
    strict_itc = ext_df[(~ext_df["is_repackaged_sampl6_9"]) & (ext_df["assay_technique"] == "ITC")]
    n_ext_pair_disjoint = int(strict_itc["strictly_pair_disjoint_leakproof"].sum())

    p1_int = pd.read_csv(PROTO_RES / "foundation_models" / "fm_internal_summary.csv")
    ft_cands = ["ChemBERTa2_MTR_FT", "ChemBERTa2_MLM_FT"]
    dc_ft = p1_int[(p1_int["regime"] == "double_cold") & (p1_int["unit"] == "pooled") & (p1_int["model"].isin(ft_cands))]
    best_ft = str(dc_ft.sort_values("r2_mean", ascending=False)["model"].iloc[0])

    n_seeds = int(pd.read_parquet(BASE_RES / "predictions_revised_canonical.parquet", columns=["seed"])["seed"].nunique())
    p3_conf = pd.read_csv(PROTO_RES / "conformal_and_calibration" / "conformal_coverage_summary.csv")
    nom_cov = int(round(float(p3_conf.loc[p3_conf["scope"] == "canonical", "nominal_coverage_pct"].max())))

    p3_fs = pd.read_csv(PROTO_RES / "conformal_and_calibration" / "fewshot_maximin_summary.csv")
    k_vals = sorted(int(k) for k in p3_fs["k_labels"].dropna().unique())
    k_low, k_high = k_vals[0], k_vals[-1]

    with plt.rc_context(rc_fig1):
        fig = plt.figure(figsize=(W * MM, H * MM))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            rot: float = 0.0,
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, rotation=rot, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def text_w(s: str, size: float, weight: str = "normal") -> float:
            tmp = ax.text(0.0, 0.0, s, fontsize=size, weight=weight)
            bb = tmp.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            w_mm = float(bb.width)
            tmp.remove()
            return w_mm

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def box(x: float, y: float, w: float, h: float, fc: str, ec: str = "none", lw: float = LW_THIN, z: int = 2) -> None:
            ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.0 if ec == "none" else lw, zorder=z))

        def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
            ax.add_patch(
                FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    arrowstyle="-|>",
                    mutation_scale=5,
                    lw=LW_MED,
                    color=INK,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=5,
                )
            )

        def place_bitmap(name: str, x: float, y: float, w: float, h: float) -> dict:
            item = ren_items[name]
            png_file = render_dir / item["png"]
            actual_sha = hashlib.sha256(png_file.read_bytes()).hexdigest()
            if actual_sha != item["png_sha256"]:
                raise ValueError(f"SHA-256 mismatch for {png_file}: expected {item['png_sha256']}, got {actual_sha}")
            with Image.open(png_file) as im:
                arr = np.asarray(im.convert("RGBA"))
            ax.imshow(arr, extent=(x, x + w, y, y + h), zorder=3, interpolation="lanczos", aspect="auto")
            ax.set_xlim(0.0, W)
            ax.set_ylim(0.0, H)
            return item

        card("a", f"Benchmark data: {n_records:,} records, {n_hosts:,} hosts, {n_guests:,} guests")
        place_bitmap("hero_cb7_adamantylammonium", *HERO_RECT)
        T("a", 7.0, 133.2, "host", FS_LABEL)
        ax.plot([11.95, 16.3], [132.5, 126.1], color=INK, lw=LW_THIN, zorder=6)
        T("a", 39.6, 106.6, "guest", FS_LABEL, ha="center")
        ax.plot([37.6, 28.0], [108.6, 115.2], color=INK, lw=LW_THIN, zorder=6)
        hero_cx = HERO_RECT[0] + 0.5 * HERO_RECT[2]
        T("a", hero_cx, 98.2, "one record: host + guest → ΔG°", FS_LABEL, ha="center")
        T("a", hero_cx, 95.0, "cucurbit[7]uril with 1-adamantylammonium", FS_SUB, MUTED, ha="center")

        sc_dg = VH_DG / (DMAX - DMIN)
        yv = lambda d: Y0_DG + (np.asarray(d) - DMIN) * sc_dg
        for tick in (0, -5, -10, -15, -20):
            ax.plot([GX0, 166.0], [float(yv(tick))] * 2, color=RULE, lw=LW_THIN, zorder=1)
            T("a", GX0 - 1.0, float(yv(tick)), f"{tick}".replace("-", "−"), FS_SUB, MUTED, ha="right", va="center")
        T("a", 50.4, Y0_DG + 0.5 * VH_DG, "ΔG° (kcal/mol)", FS_SUB, rot=90.0, ha="center", va="center")
        T("a", GX0 - 1.0, 119.6, "records", FS_SUB, MUTED, ha="right", va="center")
        T("a", GX0 - 1.0, 116.9, "hosts", FS_SUB, MUTED, ha="right", va="center")

        rng_a = np.random.default_rng(3)
        fam_height_A: float | None = None
        fam_label_texts: list[matplotlib.text.Text] = []
        for i, (label, fam_key, render_name) in enumerate(fam_ordered):
            cx = GX0 + PITCH * (i + 0.5)
            if render_name is not None:
                meta_item = place_bitmap(render_name, cx - 0.5 * CELL, 124.0, CELL, CELL)
                if fam_height_A is None:
                    fam_height_A = float(meta_item["height_A"])
            else:
                for r in range(3):
                    for c in range(3):
                        ax.add_patch(
                            FancyBboxPatch(
                                (cx - 4.4 + c * 3.1, 126.4 + r * 3.1),
                                2.5,
                                2.5,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                fc=TRAIN_L,
                                ec="none",
                                lw=0.0,
                                zorder=3,
                            )
                        )
            fam_label_texts.append(T("a", cx, 122.3, label, FS_SUB, ha="center", va="center"))
            vals = df_a.loc[df_a["revised_family_label"] == fam_key, "dg"].to_numpy()
            T("a", cx, 119.6, f"{len(vals):,}", FS_SUB, MUTED, ha="center", va="center")
            T("a", cx, 116.9, f"{int(n_hosts_by_fam[fam_key])}", FS_SUB, MUTED, ha="center", va="center")
            q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
            if len(vals) >= 40:
                grid = np.linspace(vals.min(), vals.max(), 160)
                dens = stats.gaussian_kde(vals)(grid)
                dens = dens / dens.max() * 4.9
                ax.fill_betweenx(yv(grid), cx - dens, cx + dens, fc=TRAIN, ec=INK, lw=LW_THIN, zorder=3)
            else:
                ax.scatter(
                    cx + rng_a.uniform(-2.6, 2.6, len(vals)),
                    yv(vals),
                    s=4.0,
                    fc=VAL,
                    ec="none",
                    lw=0.0,
                    zorder=3,
                )
            ax.plot([cx, cx], [float(yv(q1)), float(yv(q3))], color=INK, lw=LW_IQR, zorder=4, solid_capstyle="butt")
            ax.plot([cx], [float(yv(med))], marker="o", ms=2.6, mfc=WHITE, mec=INK, mew=LW_THIN, zorder=5)

        assert fam_height_A is not None
        scale_mm = 10.0 * (CELL / fam_height_A)
        cx0 = GX0 + 0.5 * PITCH
        sx1 = cx0 - 0.3
        sx0 = sx1 - scale_mm
        ax.plot([sx0, sx1], [124.7, 124.7], color=INK, lw=LW_MED, zorder=6, solid_capstyle="butt")
        T("a", 0.5 * (sx0 + sx1), 125.4, "10 Å", FS_SUB, MUTED, ha="center")

        card("b", "Evaluation regimes: what is held out")
        T("b", 61.6, 85.0, "rows: hosts, columns: guests", FS_SUB, MUTED)
        lx = 116.2
        for lab, fc, ec in (("train", TRAIN, "none"), ("test", INK, "none"), ("excluded", WHITE, INK), ("not measured", LIGHT_GRAY, "none")):
            if ec == "none":
                box(lx, 84.9, 1.7, 1.7, fc, "none")
            else:
                box(lx + 0.125, 84.9 + 0.125, 1.7 - 0.25, 1.7 - 0.25, fc, ec, LW_THIN)
            T("b", lx + 2.5, 85.0, lab, FS_SUB, MUTED)
            lx += 2.5 + text_w(lab, FS_SUB) + 3.0

        def draw_matrix(x0: float, y0: float, state: np.ndarray, gap_col: int | None = None, gap_row: int | None = None) -> None:
            n_r, n_c = state.shape
            for r in range(n_r):
                for c in range(n_c):
                    xx = x0 + c * PIT + (MAT_GAP if gap_col is not None and c >= gap_col else 0.0)
                    yy = y0 + (n_r - 1 - r) * PIT - (MAT_GAP if gap_row is not None and r >= gap_row else 0.0)
                    st_val = int(state[r, c])
                    if st_val == 0:
                        box(xx, yy, CS, CS, LIGHT_GRAY)
                    elif st_val == 1:
                        box(xx, yy, CS, CS, TRAIN)
                    elif st_val == 2:
                        box(xx, yy, CS, CS, INK)
                    else:
                        box(xx + 0.125, yy + 0.125, CS - 0.25, CS - 0.25, WHITE, INK, LW_THIN)

        rng_b = np.random.default_rng(5)
        meas = rng_b.random((8, 12)) < 0.62
        base = meas.astype(int)
        states: list[np.ndarray] = []

        s_rr = base.copy()
        s_rr[(rng_b.random((8, 12)) < 0.2) & meas] = 2
        states.append(s_rr)

        s_hc = base.copy()
        s_hc[[2, 6], :] = np.where(meas[[2, 6], :], 2, 0)
        states.append(s_hc)

        s_gc = base.copy()
        s_gc[:, [3, 9]] = np.where(meas[:, [3, 9]], 2, 0)
        states.append(s_gc)

        s_dc = base.copy()
        hr_hold, hc_hold = [6, 7], [9, 10, 11]
        for r in range(8):
            for c in range(12):
                if meas[r, c] and (r in hr_hold or c in hc_hold):
                    s_dc[r, c] = 2 if (r in hr_hold and c in hc_hold) else 3
        states.append(s_dc)

        s_fam = base.copy()
        s_fam[0:3, :] = np.where(meas[0:3, :], 2, 0)
        states.append(s_fam)

        s_ext = np.zeros((8, 12), dtype=int)
        s_ext[:6, :10] = base[:6, :10]
        dense_rows = np.argsort(-meas[:6, :10].sum(axis=1))[:2]
        used_cols: set[int] = set()
        for r_d in dense_rows:
            cand_cols = [int(c) for c in np.where(meas[int(r_d), :10])[0] if int(c) not in used_cols]
            chosen_cols = rng_b.choice(cand_cols, 2, replace=False)
            for c_d in chosen_cols:
                s_ext[int(r_d), int(c_d)] = 3
                used_cols.add(int(c_d))
        unmeas_6x10 = np.argwhere(~meas[:6, :10])
        for r, c in unmeas_6x10[rng_b.choice(len(unmeas_6x10), 1, replace=False)]:
            s_ext[r, c] = 2
        ug_cells = [(r, c) for r in range(6) for c in range(10, 12)]
        for idx_c in rng_b.choice(len(ug_cells), 4, replace=False):
            r, c = ug_cells[int(idx_c)]
            s_ext[r, c] = 2
        uh_cells = [(r, c) for r in range(6, 8) for c in range(10)]
        for idx_c in rng_b.choice(len(uh_cells), 3, replace=False):
            r, c = uh_cells[int(idx_c)]
            s_ext[r, c] = 2
        uh_ug_cells = [(r, c) for r in range(6, 8) for c in range(10, 12)]
        for idx_c in rng_b.choice(len(uh_ug_cells), 1, replace=False):
            r, c = uh_ug_cells[int(idx_c)]
            s_ext[r, c] = 2
        states.append(s_ext)

        mat_specs = [
            ("Row-random", f"{n_rr} folds, reference"),
            ("Host-cold", f"{n_hc} folds"),
            ("Guest-cold", f"{n_gc} folds"),
            ("Double-cold", f"{n_dc} blocks, {pct_h}% × {pct_g}%"),
            ("Family holdout", f"{n_fam} families"),
            ("External ITC", f"{n_ext_pair_disjoint} pair-disjoint ITC"),
        ]
        mat_sub_texts: list[tuple[int, matplotlib.text.Text]] = []
        for i, ((nm, sub), st) in enumerate(zip(mat_specs, states)):
            x0 = BX[i]
            T("b", x0, 80.8, nm, FS_LABEL, weight="bold")
            draw_matrix(x0, MAT_Y0, st, gap_col=10 if i == 5 else None, gap_row=6 if i == 5 else None)
            mat_sub_texts.append((i, T("b", x0, 60.4, sub, FS_SUB, MUTED)))
            if i == 1:
                for ya, yb in ((73.05, 74.35), (66.05, 67.35)):
                    ax.plot([x0 - 0.9, x0 - 0.9], [ya, yb], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
            elif i == 2:
                for xa, xb in ((66.95, 68.25), (77.45, 78.75)):
                    ax.plot([xa, xb], [78.70, 78.70], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
            elif i == 3:
                ax.plot([x0 - 0.9, x0 - 0.9], [64.30, 67.35], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
                ax.plot([104.75, 109.55], [78.70, 78.70], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
            elif i == 4:
                for (ra, rb), col in (((0, 3), INK), ((3, 5), VAL), ((5, 7), VAL), ((7, 8), VAL)):
                    ax.plot(
                        [x0 - 0.9, x0 - 0.9],
                        [MAT_Y0 + (8 - rb) * PIT + 0.1, MAT_Y0 + (8 - ra) * PIT - 0.35],
                        color=col,
                        lw=LW_MED,
                        zorder=4,
                        solid_capstyle="butt",
                    )
            elif i == 5:
                ax.plot([x0 - 0.9, x0 - 0.9], [63.50, 66.55], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")
                ax.plot([161.90, 164.95], [78.70, 78.70], color=INK, lw=LW_MED, zorder=4, solid_capstyle="butt")

        for (xa, xb), lab in (
            ((BX[1], BX[3] + 20.75), "canonical cold splits"),
            ((BX[4], BX[4] + 20.75), "host-family holdouts"),
            ((BX[5], BX[5] + 21.55), "external test"),
        ):
            ax.plot([xa, xa, xb, xb], [57.4, 56.6, 56.6, 57.4], color=MUTED, lw=LW_THIN, zorder=4)
            T("b", 0.5 * (xa + xb), 53.4, lab, FS_SUB, MUTED, ha="center")

        card("c", "Models and controls")
        col_c_texts: list[tuple[int, matplotlib.text.Text]] = []
        for gx, gy, g_idx in GROUP_POS:
            col_idx = 0 if gx == COL_X[0] else 1
            head_title, _, member_keys = MODEL_GROUPS[g_idx]
            col_c_texts.append((col_idx, T("c", gx, gy, head_title, FS_LABEL, weight="bold")))
            for j, raw_key in enumerate(member_keys):
                m_key = best_ft if raw_key is None else raw_key
                m_col, m_mk, m_filled, m_lab = MODEL_STYLE[m_key]
                yy = gy - 3.3 - j * 3.1
                if m_key == "NULL_SHORTCUT":
                    box(gx - 0.1, yy - 0.05, 2.6, 1.7, TRAIN_L, "none", z=3)
                ax.plot(
                    [gx + 1.2],
                    [yy + 0.8],
                    marker=m_mk,
                    ms=3.4 if m_key == "NULL_SHORTCUT" else 3.6,
                    mfc=m_col if m_filled else WHITE,
                    mec=INK if m_filled else m_col,
                    mew=LW_THIN,
                    ls="none",
                    zorder=5,
                )
                col_c_texts.append((col_idx, T("c", gx + 3.4, yy, m_lab, FS_SUB)))

        card("d", "Nested model selection")
        T("d", DX, 37.6, f"{n_outer_splits} outer splits ({n_rr}+{n_hc}+{n_gc}+{n_dc}+{n_fam})", FS_SUB, MUTED)
        box(DX, 33.0, TW, 3.2, TRAIN)
        box(TX, 33.0, T_TEST_W, 3.2, INK)
        T("d", DX + 0.5 * TW, 34.6, "outer training data", FS_SUB, ha="center", va="center")
        T("d", TX + 0.5 * T_TEST_W, 34.6, "test", FS_SUB, WHITE, ha="center", va="center")
        T("d", DX, 30.4, f"{n_inner_folds} inner folds, same split type", FS_SUB, MUTED)
        for k in range(n_inner_folds):
            yb = 27.6 - k * 2.2
            box(DX, yb, TW, 1.6, TRAIN_L)
            box(DX + k * TW / n_inner_folds, yb, TW / n_inner_folds, 1.6, VAL)
        T("d", DX, 18.2, "tune, stack, scale intervals", FS_SUB)
        box(DX, 12.8, TW, 3.2, TRAIN)
        T("d", DX + 0.5 * TW, 14.4, f"refit, {n_seeds} seeds", FS_SUB, ha="center", va="center")
        box(TX, 12.8, T_TEST_W, 3.2, INK)
        T("d", TX + 0.5 * T_TEST_W, 14.4, "predict", FS_SUB, WHITE, ha="center", va="center")
        arrow(111.5, 14.4, 113.7, 14.4)
        T("d", DX, 9.8, "outer training data only", FS_SUB)
        T("d", TX + T_TEST_W, 9.8, "R², MAE, bias,", FS_SUB, MUTED, ha="right")
        T("d", TX + T_TEST_W, 7.0, f"{nom_cov}% coverage", FS_SUB, MUTED, ha="right")

        card("e", "Few-guest calibration")
        T("e", 131.4, 37.6, "held-out family", FS_SUB, MUTED)
        rng_e = np.random.default_rng(12)
        pts_list: list[np.ndarray] = []
        while len(pts_list) < 24:
            cand = np.array([rng_e.uniform(132.2, 147.0), rng_e.uniform(24.6, 35.4)])
            if all(np.linalg.norm(cand - q) > 2.0 for q in pts_list):
                pts_list.append(cand)
        pts = np.asarray(pts_list)
        sel = [int(np.argmin(pts[:, 0] + pts[:, 1]))]
        while len(sel) < k_low:
            dmin = np.min(np.linalg.norm(pts[:, None, :] - pts[sel][None, :, :], axis=2), axis=1)
            dmin[sel] = -1.0
            sel.append(int(np.argmax(dmin)))
        mask = np.zeros(len(pts), dtype=bool)
        mask[sel] = True
        ax.scatter(pts[~mask, 0], pts[~mask, 1], s=5.5, fc=TRAIN, ec="none", lw=0.0, zorder=4)
        ax.scatter(pts[mask, 0], pts[mask, 1], s=9.0, fc=GUEST, ec=INK, lw=LW_THIN, zorder=5)
        T("e", 131.4, 20.6, f"k = {k_low} or {k_high}", FS_SUB)
        T("e", 131.4, 17.8, "diverse guests", FS_SUB)

        ax.plot([PX0, PX0, PX0 + PS], [PY0 + PS, PY0, PY0], color=INK, lw=LW_THIN, zorder=4)
        ax.plot([PX0, PX0 + PS], [PY0, PY0 + PS], color=MUTED, lw=LW_THIN, zorder=3)
        ax.plot([156.7, 166.0], [23.4, 32.7], color=MUTED, lw=LW_THIN, ls=(0, (4, 3)), zorder=3)
        tt = np.linspace(4.4, 11.4, 6)
        jit = np.array([0.4, -0.4, 0.3, -0.5, 0.4, -0.2])
        cal_mask = np.array([False, True, False, False, True, False])
        ax.scatter((PX0 + tt)[~cal_mask], (PY0 + tt - 3.3 + jit)[~cal_mask], s=6.5, fc=WHITE, ec=MUTED, lw=LW_THIN, zorder=4)
        ax.scatter((PX0 + tt)[cal_mask], (PY0 + tt - 3.3 + jit)[cal_mask], s=9.0, fc=GUEST, ec=INK, lw=LW_THIN, zorder=5)
        ax.scatter((PX0 + tt)[~cal_mask], (PY0 + tt + jit)[~cal_mask], s=6.5, fc=INK, ec="none", lw=0.0, zorder=5)
        arrow(PX0 + tt[2], PY0 + tt[2] - 3.3 + jit[2] + 0.6, PX0 + tt[2], PY0 + tt[2] + jit[2] - 0.7)
        T("e", PX0 + 0.5 * PS, 20.6, "measured", FS_SUB, MUTED, ha="center")
        T("e", 151.6, PY0 + 0.5 * PS, "predicted", FS_SUB, MUTED, rot=90.0, ha="center", va="center")
        T("e", 131.4, 9.8, "one offset, unit slope", FS_SUB)
        T("e", 131.4, 7.0, "other guests scored (retrospective)", FS_SUB, MUTED)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_data = ax.transData.inverted()

        for p_key, txts in panel_texts.items():
            cx, cy, cw, ch = CARDS[p_key]
            for t_obj in txts:
                bb = t_obj.get_window_extent(renderer=renderer).transformed(inv_data)
                if bb.x0 < cx - 0.1 or bb.x1 > cx + cw + 0.1 or bb.y0 < cy - 0.1 or bb.y1 > cy + ch + 0.1:
                    raise AssertionError(
                        f"Panel {p_key} text '{t_obj.get_text()}' ({bb.x0:.2f}..{bb.x1:.2f}, {bb.y0:.2f}..{bb.y1:.2f}) overflows card {CARDS[p_key]}"
                    )

        max_fam_w = 0.0
        for t_obj in fam_label_texts:
            bb = t_obj.get_window_extent(renderer=renderer).transformed(inv_data)
            max_fam_w = max(max_fam_w, float(bb.width))
            if bb.width > PITCH:
                raise AssertionError(f"Family label '{t_obj.get_text()}' width {bb.width:.2f} mm exceeds pitch {PITCH} mm")

        max_b_sub_w = 0.0
        for i, t_obj in mat_sub_texts:
            bb = t_obj.get_window_extent(renderer=renderer).transformed(inv_data)
            max_b_sub_w = max(max_b_sub_w, float(bb.width))
            limit_x = BX[i + 1] - 0.5 if i < 5 else CARDS["b"][0] + CARDS["b"][2] - 0.5
            if bb.x1 >= limit_x:
                raise AssertionError(f"Panel b subtitle '{t_obj.get_text()}' ends at {bb.x1:.2f} mm >= {limit_x:.2f} mm")

        col_c_max_x1 = [0.0, 0.0]
        col_c_max_w = [0.0, 0.0]
        for col_idx, t_obj in col_c_texts:
            bb = t_obj.get_window_extent(renderer=renderer).transformed(inv_data)
            col_c_max_x1[col_idx] = max(col_c_max_x1[col_idx], float(bb.x1))
            col_c_max_w[col_idx] = max(col_c_max_w[col_idx], float(bb.width))
            if bb.x1 >= COL_MAX_X[col_idx]:
                raise AssertionError(
                    f"Panel c col {col_idx} text '{t_obj.get_text()}' ends at {bb.x1:.2f} mm >= {COL_MAX_X[col_idx]:.2f} mm"
                )

        print(
            f"[FIG1 LAYOUT] fam_label_max_w={max_fam_w:.2f}/{PITCH:.2f} mm | "
            f"panel_b_sub_max_w={max_b_sub_w:.2f} mm | "
            f"panel_c_col0_max_x1={col_c_max_x1[0]:.2f}/<38.00 mm (max_w={col_c_max_w[0]:.2f} mm) | "
            f"panel_c_col1_max_x1={col_c_max_x1[1]:.2f}/<70.40 mm (max_w={col_c_max_w[1]:.2f} mm)",
            flush=True,
        )

        save_fig(fig, "Figure_1", receipt)


def compute_fig2_data() -> dict:
    clean_csv = SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv"
    df = pd.read_csv(clean_csv)
    g_can_map = {
        s: Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=True)
        for s in df["guest_smiles"].unique()
    }
    h_can_map = {
        s: Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=True)
        for s in df["host_smiles"].unique()
    }
    df["h_can"] = df["host_smiles"].map(h_can_map)
    df["g_can"] = df["guest_smiles"].map(g_can_map)

    if len(df) != 2383:
        raise ValueError(f"G1 failed: len(df)={len(df)}")
    if int(df["host_smiles"].nunique()) != 189 or int(df["h_can"].nunique()) != 188:
        raise ValueError(
            f"G1 host counts failed: raw={df['host_smiles'].nunique()}, can={df['h_can'].nunique()}"
        )
    if int(df["guest_smiles"].nunique()) != 1164 or int(df["g_can"].nunique()) != 1152:
        raise ValueError(
            f"G1 guest counts failed: raw={df['guest_smiles'].nunique()}, can={df['g_can'].nunique()}"
        )

    r422 = df.loc[422]
    r1198 = df.loc[1198]
    if (r422["host_name"], r422["guest_smiles"]) != ("Cucurbit[6]uril", "CC[NH3+]"):
        raise ValueError(f"G2 row 422 mismatch: {r422['host_name']}, {r422['guest_smiles']}")
    if (r1198["host_name"], r1198["guest_smiles"]) != ("p-Sulfonatocalix[4]arene", "C(C)[NH3+]"):
        raise ValueError(f"G2 row 1198 mismatch: {r1198['host_name']}, {r1198['guest_smiles']}")
    if r422["g_can"] != r1198["g_can"]:
        raise ValueError("G2 canonical SMILES mismatch between rows 422 and 1198")
    eth_rows = df.index[df["g_can"] == r422["g_can"]].tolist()
    if eth_rows != [422, 1198]:
        raise ValueError(f"G2 expected ethylammonium rows [422, 1198], got {eth_rows}")

    dcr_test = pd.read_csv(SCRUB_DATA / "folds" / "folds_double_cold_test.csv")
    dcr_held = pd.read_csv(SCRUB_DATA / "folds" / "folds_double_cold_heldout_groups.csv")
    fr = pd.read_csv(SCRUB_DATA / "folds" / "folds_random.csv")
    df["host_id"] = df.index.map(dict(zip(fr["row_index"], fr["host_id"])))
    df["guest_id"] = df.index.map(dict(zip(fr["row_index"], fr["guest_id"])))

    hh0 = set(dcr_held.loc[(dcr_held["seed"] == 0) & (dcr_held["kind"] == "held_host_id"), "id"])
    hg0 = set(dcr_held.loc[(dcr_held["seed"] == 0) & (dcr_held["kind"] == "held_guest_id"), "id"])
    te0 = set(dcr_test.loc[dcr_test["seed"] == 0, "row_index"].tolist())
    if not (
        422 in te0
        and int(df.loc[422, "host_id"]) == 8
        and 8 in hh0
        and int(df.loc[422, "guest_id"]) == 326
        and 326 in hg0
        and int(df.loc[1198, "host_id"]) == 1
        and 1 not in hh0
        and int(df.loc[1198, "guest_id"]) == 740
        and 740 not in hg0
    ):
        raise ValueError("G2 double-cold block 0 exemplar membership check failed")

    def raw_fold_recurrence(fpath: Path, can_col: str) -> tuple[list[list[int]], int, int]:
        ff = pd.read_csv(fpath)
        if len(ff) != 2383:
            raise ValueError(f"G3 expected 2383 rows in {fpath}, got {len(ff)}")
        fold_hits: list[list[int]] = []
        tot_hits = 0
        tot_rows = 0
        for f in sorted(ff["fold"].unique()):
            tr_idx = ff.loc[ff["fold"] != f, "row_index"].values
            te_idx = sorted(int(i) for i in ff.loc[ff["fold"] == f, "row_index"].values)
            tr_can = set(df.loc[tr_idx, can_col])
            hits = [i for i in te_idx if df.loc[i, can_col] in tr_can]
            fold_hits.append(hits)
            tot_hits += len(hits)
            tot_rows += len(te_idx)
        return fold_hits, tot_hits, tot_rows

    hc_fold_hits, hc_tot_hits, hc_tot_n = raw_fold_recurrence(
        SCRUB_DATA / "folds" / "folds_host_cold.csv", "h_can"
    )
    gc_fold_hits, gc_tot_hits, gc_tot_n = raw_fold_recurrence(
        SCRUB_DATA / "folds" / "folds_guest_cold.csv", "g_can"
    )
    if (hc_tot_hits, hc_tot_n) != (2, 2383):
        raise ValueError(f"G3 host-cold raw recurrence mismatch: {hc_tot_hits}/{hc_tot_n}")
    if (gc_tot_hits, gc_tot_n) != (25, 2383):
        raise ValueError(f"G3 guest-cold raw recurrence mismatch: {gc_tot_hits}/{gc_tot_n}")

    expected_dc_blocks = [
        (7, 100),
        (0, 128),
        (4, 244),
        (1, 165),
        (2, 170),
        (0, 197),
        (0, 159),
        (1, 76),
        (9, 232),
        (2, 107),
        (9, 195),
        (2, 211),
    ]
    dc_block_hits: list[list[int]] = []
    dc_pairs: list[tuple[int, int]] = []
    dc_distinct: set[int] = set()
    dc_tot_hits, dc_tot_n = 0, 0
    for b in range(12):
        hh = set(dcr_held.loc[(dcr_held["seed"] == b) & (dcr_held["kind"] == "held_host_id"), "id"])
        hg = set(dcr_held.loc[(dcr_held["seed"] == b) & (dcr_held["kind"] == "held_guest_id"), "id"])
        tr_df = df[(~df["host_id"].isin(hh)) & (~df["guest_id"].isin(hg))]
        te_idx = sorted(int(i) for i in dcr_test.loc[dcr_test["seed"] == b, "row_index"].values)
        tr_h_can = set(tr_df["h_can"])
        tr_g_can = set(tr_df["g_can"])
        h_rec = sum(1 for i in te_idx if df.loc[i, "h_can"] in tr_h_can)
        if h_rec != 0:
            raise ValueError(f"G3 double-cold block {b} host recurrence {h_rec} != 0")
        hits = [i for i in te_idx if df.loc[i, "g_can"] in tr_g_can]
        dc_block_hits.append(hits)
        dc_pairs.append((len(hits), len(te_idx)))
        dc_distinct.update(hits)
        dc_tot_hits += len(hits)
        dc_tot_n += len(te_idx)

    if (
        dc_pairs != expected_dc_blocks
        or (dc_tot_hits, dc_tot_n) != (37, 1984)
        or sum(1 for h in dc_block_hits if h) != 9
        or len(dc_distinct) != 31
    ):
        raise ValueError(
            f"G3 double-cold mismatch: pairs={dc_pairs}, tot={dc_tot_hits}/{dc_tot_n}, distinct={len(dc_distinct)}"
        )

    gold_locs = []
    for r_name, fold_list in [("HC", hc_fold_hits), ("GC", gc_fold_hits), ("DC", dc_block_hits)]:
        for f_idx, rows in enumerate(fold_list):
            for r_i in rows:
                if r_i in (422, 1198):
                    gold_locs.append((r_name, f_idx, r_i))
    if gold_locs != [("GC", 0, 422), ("GC", 4, 1198), ("DC", 0, 422)]:
        raise ValueError(f"G4 gold dot locations mismatch: {gold_locs}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    h_fps = {s: gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["host_smiles"].unique()}
    g_fps = {s: gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["guest_smiles"].unique()}

    def decompose_neighbors(folds_iter, raw_col: str, can_col: str, fps: dict) -> dict:
        n_same, n_analog, n_tot = 0, 0, 0
        rec_same, rec_analog, rec_tot = 0, 0, 0
        for tr_idx, te_idx in folds_iter:
            tr_df_f = df.loc[tr_idx]
            te_df_f = df.loc[te_idx]
            tr_can_set = set(tr_df_f[can_col].unique())
            tr_fp_list = [fps[s] for s in tr_df_f[raw_col].unique()]
            te_raw_counts = te_df_f[raw_col].value_counts()
            for s, cnt in te_raw_counts.items():
                c_smi = h_can_map[s] if raw_col == "host_smiles" else g_can_map[s]
                n_tot += 1
                rec_tot += int(cnt)
                if c_smi in tr_can_set:
                    n_same += 1
                    rec_same += int(cnt)
                elif max(DataStructs.BulkTanimotoSimilarity(fps[s], tr_fp_list)) > 0.9:
                    n_analog += 1
                    rec_analog += int(cnt)
        pct_same = 100.0 * n_same / n_tot
        pct_analog = 100.0 * n_analog / n_tot
        pct_tot = 100.0 * (n_same + n_analog) / n_tot
        return {
            "n_same": n_same,
            "n_analog": n_analog,
            "n_neither": n_tot - n_same - n_analog,
            "n_tot": n_tot,
            "pct_same": pct_same,
            "pct_analog": pct_analog,
            "pct_tot": pct_tot,
            "record_weighted": {
                "rec_same": rec_same,
                "rec_analog": rec_analog,
                "rec_neither": rec_tot - rec_same - rec_analog,
                "rec_tot": rec_tot,
                "pct_same": round(100.0 * rec_same / rec_tot, 2),
                "pct_analog": round(100.0 * rec_analog / rec_tot, 2),
                "pct_tot": round(100.0 * (rec_same + rec_analog) / rec_tot, 2),
            },
        }

    def iter_fold_table(fpath: Path):
        ff = pd.read_csv(fpath)
        for f in sorted(ff["fold"].unique()):
            yield (
                ff.loc[ff["fold"] != f, "row_index"].values,
                ff.loc[ff["fold"] == f, "row_index"].values,
            )

    def iter_role_table(fpath: Path):
        ff = pd.read_csv(fpath)
        for _, grp in ff.groupby("fold_index"):
            yield (
                grp.loc[grp["role"] == "train", "row_index"].values,
                grp.loc[grp["role"] == "test", "row_index"].values,
            )

    neighbors: dict[str, dict[str, dict]] = {}
    for code, it_fn, fp in [
        ("RR", iter_fold_table, SCRUB_DATA / "folds" / "folds_random.csv"),
        ("HC", iter_role_table, SCRUB_DATA / "canonical_cpu" / "folds" / "folds_host_canonical.csv"),
        ("GC", iter_role_table, SCRUB_DATA / "canonical_cpu" / "folds" / "folds_guest_canonical.csv"),
        ("DC", iter_role_table, SCRUB_DATA / "canonical_cpu" / "folds" / "folds_double_canonical.csv"),
    ]:
        neighbors[code] = {
            "host": decompose_neighbors(list(it_fn(fp)), "host_smiles", "h_can", h_fps),
            "guest": decompose_neighbors(list(it_fn(fp)), "guest_smiles", "g_can", g_fps),
        }

    expected_totals = {
        ("RR", "host"): 93.3,
        ("RR", "guest"): 67.7,
        ("HC", "host"): 24.3,
        ("HC", "guest"): 59.1,
        ("GC", "host"): 91.4,
        ("GC", "guest"): 15.5,
        ("DC", "host"): 28.0,
        ("DC", "guest"): 11.8,
    }
    for (code, axis), exp_val in expected_totals.items():
        got_val = round(neighbors[code][axis]["pct_tot"], 1)
        if got_val != exp_val:
            raise ValueError(f"G5 {code}-{axis} expected {exp_val}, got {got_val}")
    for code, axis in [("HC", "host"), ("GC", "guest"), ("DC", "host"), ("DC", "guest")]:
        if neighbors[code][axis]["n_same"] != 0:
            raise ValueError(f"G5 {code}-{axis} expected n_same == 0, got {neighbors[code][axis]['n_same']}")

    can_hosts = (
        df.groupby("h_can")
        .agg(host_name=("host_name", "first"), n_records=("y", "size"), raw_smiles=("host_smiles", "first"))
        .reset_index()
    )
    can_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in can_hosts["h_can"]]
    tanimoto_one_pairs = []
    homolog_hosts: set[str] = set()
    for i in range(len(can_hosts)):
        sims = DataStructs.BulkTanimotoSimilarity(can_fps[i], can_fps[i + 1 :])
        for off, sim in enumerate(sims):
            if sim == 1.0:
                j = i + 1 + off
                r_i, r_j = can_hosts.iloc[i], can_hosts.iloc[j]
                homolog_hosts.update([str(r_i["h_can"]), str(r_j["h_can"])])
                tanimoto_one_pairs.append(
                    {
                        "host_a_name": str(r_i["host_name"]),
                        "host_a_records": int(r_i["n_records"]),
                        "host_b_name": str(r_j["host_name"]),
                        "host_b_records": int(r_j["n_records"]),
                    }
                )

    receipt_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
    if receipt_dir.exists():
        g6_payload = {
            "g1_counts": {"records": 2383, "raw_hosts": 189, "can_hosts": 188, "raw_guests": 1164, "can_guests": 1152},
            "g3_raw_recurrence": {
                "host_cold": {"hits": hc_tot_hits, "total": hc_tot_n},
                "guest_cold": {"hits": gc_tot_hits, "total": gc_tot_n},
                "double_cold": {"hits": dc_tot_hits, "total": dc_tot_n, "distinct_rows": len(dc_distinct)},
            },
            "g5_entity_and_record_weighted_neighbors": neighbors,
            "g6_non_identical_host_pairs_with_morgan_r2_1024_tanimoto_eq_1": {
                "pair_count": len(tanimoto_one_pairs),
                "unique_canonical_hosts_in_clusters": len(homolog_hosts),
                "total_records_in_clusters": int(df["h_can"].isin(homolog_hosts).sum()),
                "pairs": tanimoto_one_pairs,
            },
        }
        (receipt_dir / "fig2_data_receipt.json").write_text(
            json.dumps(g6_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return {
        "raw_rows": {
            "HC": (hc_fold_hits, hc_tot_hits, hc_tot_n),
            "GC": (gc_fold_hits, gc_tot_hits, gc_tot_n),
            "DC": (dc_block_hits, dc_tot_hits, dc_tot_n),
        },
        "neighbors": neighbors,
    }


def build_figure_2(receipt: dict) -> None:
    W, H = 172.0, 54.0
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 1.8, 6.6, 5.0
    TRAIN = TRAIN_COL
    RULE = RULE_COL
    GUEST = GUEST_COL
    NEITHER_BG = LIGHT_GRAY
    FS_LETTER, FS_TITLE, FS_LABEL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED = 0.50, 0.75

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (2.5, 2.0, 55.5, 50.0),
        "b": (61.0, 2.0, 42.5, 50.0),
        "c": (106.5, 2.0, 63.0, 50.0),
    }

    rc_fig2 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    d2 = compute_fig2_data()

    render_dir = FIG2_RENDER_DIR
    ren_receipt = json.loads((render_dir / "render_receipt.json").read_text(encoding="utf-8"))
    ren_items = {item["name"]: item for item in ren_receipt["items"]}
    fig1_calix_sha = json.loads((FIG1_RENDER_DIR / "render_receipt.json").read_text(encoding="utf-8"))
    expected_calix_sha = next(
        it["inputs"]["host"]["sha256"] for it in fig1_calix_sha["items"] if it["name"] == "fam_calixarene"
    )
    if ren_items["fig2_sc4a"]["inputs"]["host"]["sha256"] != expected_calix_sha:
        raise ValueError("fig2_sc4a host SHA does not match Figure 1 fam_calixarene input")

    cb6_it = ren_items["fig2_cb6"]
    cb6_ext = [float(v) for v in cb6_it["host_extent_A"]]
    if (
        cb6_it["axis_rule"] != "hollow_axis"
        or not (2.8 <= float(cb6_it["hollow_radius_A"]) <= 3.8)
        or not (9.6 <= cb6_ext[0] <= 10.9 and 9.6 <= cb6_ext[1] <= 10.9)
        or abs(cb6_ext[0] - cb6_ext[1]) / max(cb6_ext[0], cb6_ext[1]) > 0.06
        or not (5.8 <= cb6_ext[2] <= 6.4)
    ):
        raise ValueError(f"fig2_cb6 render gate failed: {cb6_it}")
    if ren_items["fig2_ethylammonium"]["axis_rule"] != "axis_override":
        raise ValueError("fig2_ethylammonium axis_rule gate failed")

    with plt.rc_context(rc_fig2):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_boxes: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def text_w(s: str, size: float, weight: str = "normal") -> float:
            tmp = ax.text(0.0, 0.0, s, fontsize=size, weight=weight)
            bb = tmp.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            w_mm = float(bb.width)
            tmp.remove()
            return w_mm

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def place_fig2_bitmap(name: str, x0_req: float, y0_req: float, check_no_gray: bool = False) -> None:
            item = ren_items[name]
            if abs(float(item["px_per_A"]) - 24.0) > 0.05:
                raise ValueError(f"Expected 24.0 px/A for {name}, got {item['px_per_A']}")
            png_file = render_dir / item["png"]
            if hashlib.sha256(png_file.read_bytes()).hexdigest() != item["png_sha256"]:
                raise ValueError(f"SHA-256 mismatch on {png_file}")
            with Image.open(png_file) as im:
                arr = np.asarray(im.convert("RGBA"))
            alpha = arr[:, :, 3]
            ys_a, xs_a = np.where(alpha > 0)
            ph, pw = alpha.shape
            min_m = min(int(xs_a.min()), int(pw - 1 - xs_a.max()), int(ys_a.min()), int(ph - 1 - ys_a.max()))
            if min_m < 8:
                raise ValueError(f"Figure 2 3D render {name} margin {min_m} px < 8 px")
            if check_no_gray:
                fg = arr[alpha > 20][:, :3].astype(float)
                sat = fg.max(axis=1) - fg.min(axis=1)
                lum = fg.mean(axis=1)
                if int(((sat < 18) & (lum > 150)).sum()) != 0:
                    raise ValueError(f"Neutral light-gray host stick pixel leak detected in {name}")
            x0 = round(x0_req * DPI / 25.4) * 25.4 / DPI
            y0 = round(y0_req * DPI / 25.4) * 25.4 / DPI
            w_mm = pw * 25.4 / DPI
            h_mm = ph * 25.4 / DPI
            ax.imshow(arr, extent=(x0, x0 + w_mm, y0, y0 + h_mm), zorder=3, interpolation="lanczos", aspect="auto")
            ax.set_xlim(0.0, W)
            ax.set_ylim(0.0, H)

        card("a", "One cation, two raw SMILES")
        place_fig2_bitmap("fig2_sc4a", 7.37, 29.00)
        place_fig2_bitmap("fig2_ethylammonium", 26.94, 32.55, check_no_gray=True)
        place_fig2_bitmap("fig2_cb6", 38.37, 29.00)

        T("a", 30.50, 29.3, "ethylammonium", FS_SUB, INK, ha="center")
        T("a", 15.50, 25.6, "p-sulfonatocalix[4]arene", FS_SUB, MUTED, ha="center")
        T("a", 46.50, 25.6, "cucurbit[6]uril", FS_SUB, MUTED, ha="center")

        s_left, s_right = "C(C)[NH3+]", "CC[NH3+]"
        T("a", 15.50, 19.8, s_left, FS_LABEL, INK, weight="bold", ha="center")
        T("a", 46.50, 19.8, s_right, FS_LABEL, INK, weight="bold", ha="center")
        w1 = text_w(s_left, FS_LABEL, "bold")
        w2 = text_w(s_right, FS_LABEL, "bold")
        bx0 = 15.50 + 0.5 * w1 + 1.0
        bx1 = 46.50 - 0.5 * w2 - 1.0
        ax.plot([bx0, bx1], [20.7, 20.7], color=INK, lw=LW_THIN, solid_capstyle="butt", zorder=4)
        ax.plot([30.50, 30.50], [20.7, 28.4], color=INK, lw=LW_THIN, solid_capstyle="butt", zorder=4)

        for x_ctr, sq_fc, side_lbl in [
            (15.50, TRAIN, "training record"),
            (46.50, INK, "test record"),
        ]:
            lw_txt = text_w(side_lbl, FS_SUB)
            tot_w = 1.6 + 0.7 + lw_txt
            sx = x_ctr - 0.5 * tot_w
            ax.add_patch(Rectangle((sx, 13.0), 1.6, 1.6, fc=sq_fc, ec="none", zorder=4))
            panel_boxes["a"].append((f"sq:{side_lbl}", (sx, 13.0, sx + 1.6, 14.6)))
            T("a", sx + 2.3, 13.1, side_lbl, FS_SUB, INK, ha="left")
        T("a", 30.50, 6.4, "raw-string double-cold block 0", FS_SUB, MUTED, ha="center")

        card("b", "Raw-split recurrence")
        b_rows = [
            ("Host-cold", 40.6, 37.2, "HC", "2 / 2,383 (0.08%)"),
            ("Guest-cold", 29.2, 25.8, "GC", "25 / 2,383 (1.05%)"),
            ("Double-cold", 17.8, 14.4, "DC", "37 / 1,984 (1.87%)"),
        ]
        plotted_gold = 0
        for row_lbl, ly, cy, code, cnt_lbl in b_rows:
            T("b", 62.8, ly, row_lbl, FS_LABEL, INK, weight="bold", ha="left")
            T("b", 101.6, ly, cnt_lbl, FS_SUB, MUTED, ha="right")
            fold_hits, _, _ = d2["raw_rows"][code]
            non_empty = [rows for rows in fold_hits if rows]
            cx = 63.2
            first_dot = True
            for g_idx, rows in enumerate(non_empty):
                if g_idx > 0:
                    cx += 0.85 + 0.45
                for j_idx, r_idx in enumerate(rows):
                    if not first_dot and j_idx > 0:
                        cx += 0.85
                    first_dot = False
                    is_gold = r_idx in (422, 1198)
                    if is_gold:
                        plotted_gold += 1
                    r_dot = 0.41 if is_gold else 0.35
                    ax.add_patch(
                        mpatches.Circle(
                            (cx, cy),
                            radius=r_dot,
                            fc=GUEST if is_gold else INK,
                            ec=INK if is_gold else "none",
                            lw=LW_THIN if is_gold else 0.0,
                            zorder=6 if is_gold else 4,
                        )
                    )
                    panel_boxes["b"].append((f"dot:{code}:{r_idx}", (cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot)))
        if plotted_gold != 3:
            raise ValueError(f"G4 expected 3 plotted gold dots, got {plotted_gold}")
        ax.add_patch(mpatches.Circle((63.3, 7.1), radius=0.38, fc=GUEST, ec=INK, lw=LW_THIN, zorder=5))
        panel_boxes["b"].append(("leg_gold", (62.9, 6.7, 63.7, 7.5)))
        T("b", 64.4, 6.4, "ethylammonium in a", FS_SUB, MUTED, ha="left")

        card("c", "Canonical training neighbor")
        lx = 108.3
        for sw_fc, sw_ec, sw_lbl in [
            (TRAIN, "none", "same"),
            (INK, "none", "analog > 0.90"),
            (NEITHER_BG, RULE, "neither"),
        ]:
            ax.add_patch(
                Rectangle(
                    (lx, 41.9),
                    1.7,
                    1.7,
                    fc=sw_fc,
                    ec=sw_ec,
                    lw=0.0 if sw_ec == "none" else LW_THIN,
                    zorder=4,
                )
            )
            panel_boxes["c"].append((f"swatch:{sw_lbl}", (lx, 41.9, lx + 1.7, 43.6)))
            T("c", lx + 2.3, 42.0, sw_lbl, FS_SUB, INK, ha="left")
            lx += 2.3 + text_w(sw_lbl, FS_SUB) + 2.4

        BAR_X0, BAR_W, BAR_H = 128.5, 31.0, 2.35
        VAL_X = 160.5
        c_groups = [
            ("Row-random", "RR", 36.6, 33.7, 36.3),
            ("Host-cold", "HC", 29.2, 26.3, 28.9),
            ("Guest-cold", "GC", 21.8, 18.9, 21.5),
            ("Double-cold", "DC", 14.4, 11.5, 14.1),
        ]
        for reg_lbl, code, yh, yg, y_mid in c_groups:
            T("c", 108.3, y_mid, reg_lbl, FS_SUB, INK, weight="bold", ha="left", va="center")
            for sub_lbl, axis, y0 in [("host", "host", yh), ("guest", "guest", yg)]:
                T("c", 127.6, y0 + 0.5 * BAR_H, sub_lbl, FS_SUB, MUTED, ha="right", va="center")
                ax.add_patch(Rectangle((BAR_X0, y0), BAR_W, BAR_H, fc=NEITHER_BG, ec=RULE, lw=LW_THIN, zorder=2))
                panel_boxes["c"].append((f"bar:{code}:{axis}", (BAR_X0, y0, BAR_X0 + BAR_W, y0 + BAR_H)))
                nb = d2["neighbors"][code][axis]
                w_same = BAR_W * (nb["n_same"] / nb["n_tot"])
                w_ana = BAR_W * (nb["n_analog"] / nb["n_tot"])
                if w_same > 0:
                    ax.add_patch(Rectangle((BAR_X0, y0), w_same, BAR_H, fc=TRAIN, ec="none", zorder=3))
                if w_ana > 0:
                    ax.add_patch(Rectangle((BAR_X0 + w_same, y0), w_ana, BAR_H, fc=INK, ec="none", zorder=3))
                T("c", VAL_X, y0 + 0.5 * BAR_H, f"{nb['pct_tot']:.1f}%", FS_SUB, INK, ha="left", va="center")

        ax.plot([BAR_X0, BAR_X0 + BAR_W], [10.3, 10.3], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
        for xv, tk_lbl in [(BAR_X0, "0"), (BAR_X0 + 0.5 * BAR_W, "50"), (BAR_X0 + BAR_W, "100")]:
            ax.plot([xv, xv], [9.6, 10.3], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
            T("c", xv, 7.3, tk_lbl, FS_SUB, MUTED, ha="center")
        T("c", BAR_X0 + 0.5 * BAR_W, 4.4, "unique test-fold molecules (%)", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        for p_key, txts in panel_texts.items():
            cx0, cy0, cw, ch = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()))
                for t in txts
            ]
            for s_txt, bb in bboxes:
                if (
                    bb.x0 < cx0 + 1.5
                    or bb.x1 > cx0 + cw - 1.5
                    or bb.y0 < cy0 + 1.5
                    or bb.y1 > cy0 + ch - 1.5
                ):
                    raise ValueError(
                        f"G7 margin violation in panel {p_key} for '{s_txt}': "
                        f"bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f}) vs card=({cx0},{cy0},{cx0+cw},{cy0+ch})"
                    )
            for i_b in range(len(bboxes)):
                s1, b1 = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2, b2 = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in panel {p_key}: '{s1}' overlaps '{s2}'")
                for p_lbl, (px0, py0, px1, py1) in panel_boxes[p_key]:
                    if b1.x0 < px1 - 0.05 and px0 < b1.x1 - 0.05 and b1.y0 < py1 - 0.05 and py0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text-patch overlap in panel {p_key}: '{s1}' overlaps '{p_lbl}'")
            pboxes = panel_boxes[p_key]
            for i_p in range(len(pboxes)):
                l1, (ax0, ay0, ax1, ay1) = pboxes[i_p]
                for j_p in range(i_p + 1, len(pboxes)):
                    l2, (bx0_p, by0_p, bx1_p, by1_p) = pboxes[j_p]
                    if ax0 < bx1_p - 0.02 and bx0_p < ax1 - 0.02 and ay0 < by1_p - 0.02 and by0_p < ay1 - 0.02:
                        raise ValueError(f"G7 patch-patch overlap in panel {p_key}: '{l1}' overlaps '{l2}'")

        save_fig(fig, "Figure_2", receipt)


def build_figure_3(receipt: dict) -> None:
    W, H = 172.0, 125.0
    CARD_BG = WHITE
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 2.4, 7.4, 5.0
    TRAIN_L = TRAIN_LIGHT
    RULE = RULE_COL
    MBAR_COL = VALID_COL
    FS_LETTER, FS_TITLE, FS_LABEL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_BAR = 0.50, 0.75, 1.00
    SCALE = 24.0

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "key": (3.0, 3.0, 37.0, 119.0),
        "abcd": (42.0, 3.0, 88.0, 119.0),
        "e": (132.0, 3.0, 37.0, 119.0),
    }

    BLOCKS: list[tuple[float, float, float]] = [
        (85.7, 104.5, 105.8),
        (69.7, 81.3, 82.6),
        (50.1, 65.3, 66.6),
        (37.7, 45.7, 47.0),
        (10.9, 33.3, 34.6),
    ]

    rc_fig3 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    summ = pd.read_csv(BASE_RES / "revised_metrics_summary.csv")
    boot = pd.read_csv(BASE_RES / "bootstrap_cis_revised_canonical.csv")
    pcan = pd.read_parquet(BASE_RES / "predictions_revised_canonical.parquet")
    p1_can = pd.read_parquet(PROTO_RES / "foundation_models" / "fm_canonical_preds.parquet")
    p1_int = pd.read_csv(PROTO_RES / "foundation_models" / "fm_internal_summary.csv")
    p1_boot = pd.read_csv(PROTO_RES / "foundation_models" / "fm_double_cold_bootstrap.csv")
    p2_can = pd.read_parquet(PROTO_RES / "complementarity_3d" / "proxy2d_preds.parquet")
    p2_int = pd.read_csv(PROTO_RES / "complementarity_3d" / "comp3d_internal_summary.csv")
    p2_boot = pd.read_csv(PROTO_RES / "complementarity_3d" / "comp3d_paired_bootstrap.csv")
    p3_can = pd.read_parquet(PROTO_RES / "conformal_and_calibration" / "conformal_canonical_preds.parquet")
    p3_int = pd.read_csv(PROTO_RES / "conformal_and_calibration" / "blending_gating_internal_summary.csv")
    p4_c1 = pd.read_csv(PROTO_RES / "supramolecular_chemistry" / "c1_franks_masson_internal.csv")
    p4_c3 = pd.read_csv(PROTO_RES / "supramolecular_chemistry" / "c3_open_pore_3d_internal.csv")

    ft_cands = ["ChemBERTa2_MTR_FT", "ChemBERTa2_MLM_FT"]
    dc_ft = p1_int[
        (p1_int["regime"] == "double_cold")
        & (p1_int["unit"] == "pooled")
        & (p1_int["model"].isin(ft_cands))
    ]
    best_ft = str(dc_ft.sort_values("r2_mean", ascending=False)["model"].iloc[0])
    if best_ft != "ChemBERTa2_MTR_FT":
        raise ValueError(f"Expected best_ft == 'ChemBERTa2_MTR_FT', got {best_ft}")

    def single_val(df_sub: pd.DataFrame, col: str, ctx: str, allow_empty: bool = False) -> float:
        if len(df_sub) == 0 and allow_empty:
            return float("nan")
        if len(df_sub) != 1:
            raise ValueError(f"Expected 1 row for {ctx}, got {len(df_sub)}")
        return float(df_sub[col].iloc[0])

    def get_r2(reg: str, m: str) -> float:
        if m == "Naive_50_50":
            return single_val(
                p3_int[(p3_int["regime"] == reg) & (p3_int["unit"] == "pooled") & (p3_int["model"] == m)],
                "r2_mean",
                f"p3_int:{reg}:{m}",
            )
        if m == "3D_OpenPore_FullComp_RF":
            return single_val(
                p4_c3[(p4_c3["record_type"] == "pooled") & (p4_c3["regime"] == reg) & (p4_c3["model"] == m)],
                "r2",
                f"p4_c3:{reg}:{m}",
            )
        if m == "2D_PackingElecProxy_RF":
            return single_val(
                p2_int[(p2_int["regime"] == reg) & (p2_int["unit"] == "pooled") & (p2_int["model"] == m)],
                "r2_mean",
                f"p2_int:{reg}:{m}",
            )
        if m in ("FM2026_GuestFormula_RF", "FM2026_HostGuestFormula_RF"):
            return single_val(
                p4_c1[(p4_c1["record_type"] == "pooled") & (p4_c1["regime"] == reg) & (p4_c1["model"] == m)],
                "r2",
                f"p4_c1:{reg}:{m}",
            )
        if m in set(p1_int["model"]):
            return single_val(
                p1_int[(p1_int["regime"] == reg) & (p1_int["unit"] == "pooled") & (p1_int["model"] == m)],
                "r2_mean",
                f"p1_int:{reg}:{m}",
                allow_empty=True,
            )
        return single_val(
            summ[(summ["regime"] == reg) & (summ["unit"] == "pooled") & (summ["model"] == m)],
            "r2_mean",
            f"summ:{reg}:{m}",
        )

    def get_margin_bar(reg: str, m: str) -> tuple[float, float, str] | None:
        if reg == "row_random" or m in NULL_ORDER:
            return None
        if m in ("PAIR_RF", "XGB_pair", "ECFP_RF", "AttentiveFP", "GINE"):
            r = boot[
                (boot["regime"] == reg)
                & (boot["aggregation"] == "pooled")
                & (boot["bootstrap_scheme"] == "owen_crossed")
                & (boot["model"] == m)
            ]
            if len(r) == 1:
                return float(r["margin_ci_lo"].iloc[0]), float(r["margin_ci_hi"].iloc[0]), "bootstrap_cis_revised_canonical.csv"
        if m == "2D_PackingElecProxy_RF":
            r = p2_boot[
                (p2_boot["regime"] == reg)
                & (p2_boot["stratum"].isin(["host_cold_all", "guest_cold_all", "double_cold_all_1716"]))
                & (p2_boot["aggregation"] == "pooled")
                & (p2_boot["bootstrap_scheme"] == "owen_crossed")
                & (p2_boot["model"] == m)
                & (p2_boot["comparator"] == "best_tuned_null")
            ]
            if len(r) == 1:
                return float(r["delta_r2_ci95_lo"].iloc[0]), float(r["delta_r2_ci95_hi"].iloc[0]), "comp3d_paired_bootstrap.csv"
        if reg == "double_cold" and m in ("MoLFormer_XL_Ridge", "ChemBERTa2_MTR_RF", best_ft, "UniMol_3D_Ridge"):
            r = p1_boot[
                (p1_boot["aggregation"] == "pooled")
                & (p1_boot["bootstrap_scheme"] == "owen_crossed")
                & (p1_boot["model"] == m)
            ]
            if len(r) == 1:
                return float(r["margin_ci_lo"].iloc[0]), float(r["margin_ci_hi"].iloc[0]), "fm_double_cold_bootstrap.csv"
        return None

    def get_eq_bar(m: str) -> tuple[float, float, str] | None:
        if m in ("PAIR_RF", "XGB_pair", "ECFP_RF", "AttentiveFP", "GINE"):
            r = boot[
                (boot["regime"] == "double_cold")
                & (boot["aggregation"] == "equal_block")
                & (boot["bootstrap_scheme"] == "owen_crossed")
                & (boot["model"] == m)
            ]
            if len(r) == 1:
                return (
                    float(r["margin_ci_lo"].iloc[0]),
                    float(r["margin_ci_hi"].iloc[0]),
                    "bootstrap_cis_revised_canonical.csv",
                )
        if m == "2D_PackingElecProxy_RF":
            r = p2_boot[
                (p2_boot["regime"] == "double_cold")
                & (p2_boot["stratum"] == "double_cold_all_1716")
                & (p2_boot["aggregation"] == "equal_block")
                & (p2_boot["bootstrap_scheme"] == "owen_crossed")
                & (p2_boot["model"] == m)
                & (p2_boot["comparator"] == "best_tuned_null")
            ]
            if len(r) == 1:
                return (
                    float(r["delta_r2_ci95_lo"].iloc[0]),
                    float(r["delta_r2_ci95_hi"].iloc[0]),
                    "comp3d_paired_bootstrap.csv",
                )
        return None

    row_defs: list[tuple[str, str, float, bool]] = []
    for g_idx, (_, _, g_items) in enumerate(MODEL_GROUPS):
        if g_idx < 3:
            _, b_hi, _ = BLOCKS[g_idx]
            for j, raw_k in enumerate(g_items):
                mk_key = best_ft if raw_k is None else str(raw_k)
                row_defs.append((mk_key, MODEL_STYLE[mk_key][3], round(b_hi - 2.2 - j * 3.6, 2), False))
        else:
            _, b3_hi, _ = BLOCKS[3]
            formula_keys = [str(k) for k in g_items if k != "NULL_SHORTCUT"]
            for j, mk_key in enumerate(formula_keys):
                row_defs.append((mk_key, MODEL_STYLE[mk_key][3], round(b3_hi - 2.2 - j * 3.6, 2), False))
            if "NULL_SHORTCUT" not in g_items:
                raise ValueError("NULL_SHORTCUT missing from MODEL_GROUPS[3]")
            _, b4_hi, _ = BLOCKS[4]
            for j, nk in enumerate(NULL_ORDER):
                row_defs.append((nk, MODEL_LABEL[nk], round(b4_hi - 2.2 - j * 3.6, 2), True))

    expected_ys = [
        102.3, 98.7, 95.1, 91.5, 87.9,
        79.1, 75.5, 71.9,
        63.1, 59.5, 55.9, 52.3,
        43.5, 39.9,
        31.1, 27.5, 23.9, 20.3, 16.7, 13.1,
    ]
    if [r[2] for r in row_defs] != expected_ys:
        raise ValueError(f"Row y-centres mismatch: {[r[2] for r in row_defs]} vs {expected_ys}")

    regimes = [
        ("a", "row_random", "Row-random", "n = 2,383", 44.0, 63.2, 0.02, 0.82, [0.2, 0.4, 0.6]),
        ("b", "host_cold", "Host-cold", "n = 2,383", 65.6, 84.8, -0.16, 0.64, [0.0, 0.2, 0.4, 0.6]),
        ("c", "guest_cold", "Guest-cold", "n = 2,383", 87.2, 106.4, 0.02, 0.82, [0.2, 0.4, 0.6]),
        ("d", "double_cold", "Double-cold", "n = 1,716", 108.8, 128.0, -0.33, 0.47, [-0.2, 0.0, 0.2, 0.4]),
    ]

    non_finite_cells: set[tuple[str, str]] = set()
    bar_counts: dict[str, int] = {}
    null_check: list[tuple[str, float]] = []
    printed_margins: dict[tuple[str, str], str] = {}
    pooled_receipt_rows: list[dict] = []

    for p_key, reg, *_ in regimes:
        sub_p = summ[(summ["regime"] == reg) & (summ["unit"] == "pooled")].set_index("model")
        bn_name = str(sub_p.loc["PAIR_RF", "best_null_seed0"])
        bn_val = float(sub_p.loc["PAIR_RF", "best_null_r2_mean"])
        null_vals = {nk: get_r2(reg, nk) for nk in NULL_ORDER}
        argmax_nk = max(null_vals, key=null_vals.get)
        if argmax_nk != bn_name or abs(null_vals[argmax_nk] - bn_val) > 1e-6:
            raise ValueError(f"Best null mismatch in {reg}: {bn_name}={bn_val} vs {argmax_nk}={null_vals[argmax_nk]}")
        null_check.append((bn_name, round(bn_val, 3)))
        bar_counts[p_key] = 0
        for m_key, _, _, _ in row_defs:
            val = get_r2(reg, m_key)
            if not np.isfinite(val):
                non_finite_cells.add((m_key, reg))
                pooled_receipt_rows.append({"panel": p_key, "regime": reg, "model": m_key, "r2_mean": None, "margin_mean": None, "bar": None})
                continue
            margin = val - bn_val
            if m_key in ("Naive_50_50", "FM2026_HostGuestFormula_RF"):
                if margin <= 0.0:
                    raise ValueError(f"Expected positive margin for {m_key} in {reg}, got {margin}")
                printed_margins[(reg, m_key)] = fmt(margin, 3, plus=True)
            bar_info = get_margin_bar(reg, m_key)
            if bar_info is not None:
                lo, hi, src = bar_info
                if not (lo < margin < hi):
                    raise ValueError(f"Bar bounds violation for {m_key} in {reg}: {lo} < {margin} < {hi}")
                bar_counts[p_key] += 1
                pooled_receipt_rows.append(
                    {
                        "panel": p_key,
                        "regime": reg,
                        "model": m_key,
                        "r2_mean": round(val, 6),
                        "margin_mean": round(margin, 6),
                        "bar_lo": round(lo, 6),
                        "bar_hi": round(hi, 6),
                        "bar_source": src,
                    }
                )
            else:
                pooled_receipt_rows.append(
                    {
                        "panel": p_key,
                        "regime": reg,
                        "model": m_key,
                        "r2_mean": round(val, 6),
                        "margin_mean": round(margin, 6),
                        "bar": None,
                    }
                )

    if null_check != [
        ("sim_knn_tuned", 0.589),
        ("additive", 0.284),
        ("sim_knn_tuned", 0.536),
        ("additive", 0.208),
    ]:
        raise ValueError(f"Strongest baseline check failed: {null_check}")
    if non_finite_cells != {(best_ft, "row_random")}:
        raise ValueError(f"Unexpected non-finite cells: {non_finite_cells}")
    if [bar_counts[k] for k in ("a", "b", "c", "d")] != [0, 6, 6, 10]:
        raise ValueError(f"Unexpected bar counts: {bar_counts}")

    anchors = {
        ("host_cold", "Naive_50_50"): 0.482,
        ("guest_cold", "Naive_50_50"): 0.659,
        ("double_cold", "Naive_50_50"): 0.390,
        ("host_cold", "FM2026_HostGuestFormula_RF"): 0.508,
        ("guest_cold", "FM2026_HostGuestFormula_RF"): 0.640,
        ("double_cold", "FM2026_HostGuestFormula_RF"): 0.405,
        ("host_cold", "PAIR_RF"): 0.434,
        ("guest_cold", "PAIR_RF"): 0.643,
        ("double_cold", "PAIR_RF"): 0.378,
    }
    for (reg_a, m_a), exp_r2 in anchors.items():
        got_r2 = round(get_r2(reg_a, m_a), 3)
        if got_r2 != exp_r2:
            raise ValueError(f"Anchor mismatch for {m_a} on {reg_a}: expected {exp_r2}, got {got_r2}")

    exp_printed = {
        ("host_cold", "Naive_50_50"): "+0.198",
        ("guest_cold", "Naive_50_50"): "+0.123",
        ("double_cold", "Naive_50_50"): "+0.181",
        ("host_cold", "FM2026_HostGuestFormula_RF"): "+0.223",
        ("guest_cold", "FM2026_HostGuestFormula_RF"): "+0.104",
        ("double_cold", "FM2026_HostGuestFormula_RF"): "+0.197",
    }
    for k_pm, exp_s in exp_printed.items():
        if printed_margins[k_pm] != exp_s:
            raise ValueError(f"Printed ΔR² mismatch on {k_pm}: expected {exp_s}, got {printed_margins[k_pm]}")

    dc_base = pcan[pcan["regime"] == "double_cold"].copy()
    yt_by_block: dict[int, np.ndarray] = {}
    n_per_block: list[int] = []
    ref_s0 = dc_base[(dc_base["model"] == "PAIR_RF") & (dc_base["seed"] == 0)]
    for b in range(12):
        gb = ref_s0[ref_s0["fold_index"] == b].sort_values("row_index")
        yt_by_block[b] = gb["y_true"].to_numpy(dtype=float)
        n_per_block.append(int(len(gb)))
    exp_block_sizes = [102, 162, 131, 68, 118, 179, 105, 215, 138, 100, 112, 286]
    if n_per_block != exp_block_sizes or sum(n_per_block) != 1716:
        raise ValueError(f"Block size check failed: {n_per_block}")

    r2_grid: dict[tuple[str, int, int], float] = {}
    model_source: dict[str, str] = {}

    def ingest_parquet(df_src: pd.DataFrame, models: list[str], src_name: str) -> None:
        sub = df_src[(df_src["regime"] == "double_cold") & (df_src["model"].isin(models))].copy()
        if "fold_index" not in sub.columns:
            sub["fold_index"] = sub["fold_id"].str.extract(r"(\d+)$").astype(int)
        for m_name in models:
            model_source[m_name] = src_name
            sm = sub[sub["model"] == m_name]
            for s in range(5):
                for b in range(12):
                    grp = sm[(sm["seed"] == s) & (sm["fold_index"] == b)].sort_values("row_index")
                    if len(grp) != n_per_block[b]:
                        raise ValueError(f"Row count mismatch for {m_name} s={s} b={b}: {len(grp)} != {n_per_block[b]}")
                    if not np.allclose(grp["y_true"].to_numpy(dtype=float), yt_by_block[b], atol=1e-9):
                        raise ValueError(f"y_true mismatch for {m_name} s={s} b={b}")
                    val = r2_std(yt_by_block[b], grp["y_pred"].to_numpy(dtype=float))
                    if not np.isfinite(val):
                        raise ValueError(f"Non-finite R2 for {m_name} s={s} b={b}")
                    r2_grid[(m_name, s, b)] = val

    ingest_parquet(
        pcan,
        ["PAIR_RF", "XGB_pair", "ECFP_RF", "AttentiveFP", "GINE"] + list(NULL_ORDER),
        "predictions_revised_canonical.parquet",
    )
    ingest_parquet(p3_can, ["Naive_50_50"], "conformal_canonical_preds.parquet")
    ingest_parquet(p2_can, ["2D_PackingElecProxy_RF"], "proxy2d_preds.parquet")
    ingest_parquet(
        p1_can,
        ["MoLFormer_XL_Ridge", "ChemBERTa2_MTR_RF", best_ft, "UniMol_3D_Ridge"],
        "fm_canonical_preds.parquet",
    )

    def ingest_chemistry_csv(df_src: pd.DataFrame, models: list[str], src_name: str) -> None:
        sub = df_src[
            (df_src["record_type"] == "fold")
            & (df_src["regime"] == "double_cold")
            & (df_src["model"].isin(models))
        ].copy()
        for m_name in models:
            model_source[m_name] = src_name
            sm = sub[sub["model"] == m_name]
            if len(sm) != 12:
                raise ValueError(f"Expected 12 fold rows for {m_name} in {src_name}, got {len(sm)}")
            for _, r_fold in sm.iterrows():
                b = int(str(r_fold["fold_id"]).split("_")[-1])
                preds_5 = np.asarray(json.loads(str(r_fold["seed_predictions_log10_Ka"])), dtype=float)
                if preds_5.shape != (5, n_per_block[b]):
                    raise ValueError(f"Shape mismatch for {m_name} b={b}: {preds_5.shape}")
                seed_r2s = [r2_std(yt_by_block[b], preds_5[s]) for s in range(5)]
                if abs(float(np.mean(seed_r2s)) - float(r_fold["r2"])) > 1e-9:
                    raise ValueError(f"Chemistry table mean R2 mismatch for {m_name} b={b}")
                if abs(float(np.std(seed_r2s, ddof=1)) - float(r_fold["r2_seed_sd"])) > 1e-9:
                    raise ValueError(f"Chemistry table R2 SD mismatch for {m_name} b={b}")
                for s in range(5):
                    r2_grid[(m_name, s, b)] = float(seed_r2s[s])

    ingest_chemistry_csv(p4_c3, ["3D_OpenPore_FullComp_RF"], "c3_open_pore_3d_internal.csv")
    ingest_chemistry_csv(
        p4_c1,
        ["FM2026_HostGuestFormula_RF", "FM2026_GuestFormula_RF"],
        "c1_franks_masson_internal.csv",
    )

    all_keys = [r[0] for r in row_defs]
    for m_k in all_keys:
        for s in range(5):
            for b in range(12):
                if (m_k, s, b) not in r2_grid or not np.isfinite(r2_grid[(m_k, s, b)]):
                    raise ValueError(f"Missing finite R2 cell: {(m_k, s, b)}")

    env_sb: dict[tuple[int, int], float] = {}
    win_sb: dict[tuple[int, int], str] = {}
    for s in range(5):
        for b in range(12):
            best_nm = max(NULL_ORDER, key=lambda nm: r2_grid[(nm, s, b)])
            win_sb[(s, b)] = best_nm
            env_sb[(s, b)] = r2_grid[(best_nm, s, b)]

    env_mean_5seed = float(np.mean([env_sb[(s, b)] for s in range(5) for b in range(12)]))
    env_mean_seed0 = float(np.mean([env_sb[(0, b)] for b in range(12)]))
    if abs(env_mean_5seed - 0.24601) > 5e-5 or abs(env_mean_seed0 - 0.24677) > 5e-5:
        raise ValueError(f"ENV mean check failed: 5seed={env_mean_5seed}, seed0={env_mean_seed0}")

    env_bar_b = {b: float(np.mean([env_sb[(s, b)] for s in range(5)])) for b in range(12)}
    block_order = sorted(range(12), key=lambda b: (-env_bar_b[b], b))

    winner_modal: dict[int, str] = {}
    for b in range(12):
        counts = {nm: sum(1 for s in range(5) if win_sb[(s, b)] == nm) for nm in NULL_ORDER}
        winner_modal[b] = max(NULL_ORDER, key=lambda nm: (counts[nm], -NULL_ORDER.index(nm)))
    if len(set(winner_modal.values())) < 2:
        raise ValueError(f"Expected winner dots across >=2 baselines, got {winner_modal}")

    pooled_bn = float(
        summ[(summ["regime"] == "double_cold") & (summ["unit"] == "pooled") & (summ["model"] == "PAIR_RF")][
            "best_null_r2_mean"
        ].iloc[0]
    )

    tiles: dict[tuple[str, int], float] = {}
    eq_mean: dict[str, float] = {}
    eq_seed_vals: dict[str, list[float]] = {}
    pos_seed_vals: dict[str, list[int]] = {}
    pooled_margin_dc: dict[str, float] = {}

    for m_k in all_keys:
        for b in range(12):
            tiles[(m_k, b)] = float(np.mean([r2_grid[(m_k, s, b)] - env_sb[(s, b)] for s in range(5)]))
        s_eqs = []
        s_pos = []
        for s in range(5):
            diffs = [r2_grid[(m_k, s, b)] - env_sb[(s, b)] for b in range(12)]
            s_eqs.append(float(np.mean(diffs)))
            s_pos.append(int(sum(d > 0.0 for d in diffs)))
        eq_seed_vals[m_k] = s_eqs
        pos_seed_vals[m_k] = s_pos
        eq_mean[m_k] = float(np.mean([tiles[(m_k, b)] for b in range(12)]))
        if abs(eq_mean[m_k] - float(np.mean(s_eqs))) > 1e-12:
            raise ValueError(f"Tile vs seed EQ mean drift on {m_k}")
        pooled_margin_dc[m_k] = get_r2("double_cold", m_k) - pooled_bn

    exp_eq_checks = {
        "Naive_50_50": 0.09565,
        "PAIR_RF": 0.08545,
        "3D_OpenPore_FullComp_RF": 0.04562,
        "2D_PackingElecProxy_RF": 0.05346,
        "XGB_pair": 0.04099,
        "ECFP_RF": -0.08302,
        "AttentiveFP": -0.06769,
        "GINE": -0.21684,
        "MoLFormer_XL_Ridge": 0.01999,
        "ChemBERTa2_MTR_RF": 0.02929,
        best_ft: -0.03676,
        "UniMol_3D_Ridge": -0.03067,
        "additive": -0.12811,
        "guest_only_RF": -0.12021,
        "host_only_RF": -0.18459,
        "sim_knn_tuned": -0.25112,
        "cond_only_RF": -0.25857,
        "source_only_RF": -0.29980,
    }
    for m_chk, exp_v in exp_eq_checks.items():
        if abs(eq_mean[m_chk] - exp_v) > 5e-5:
            raise ValueError(f"EQ mismatch on {m_chk}: got {eq_mean[m_chk]:.6f}, expected {exp_v:.5f}")

    def div_color(v: float) -> tuple[float, float, float]:
        return div_color_editorial(v, clamp=0.30)

    with plt.rc_context(rc_fig3):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str | None = None, has_letter: bool = True) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w, tint_h=(h if key == "key" else 0.0))
            if title is not None:
                if has_letter:
                    T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
                    T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
                else:
                    T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def draw_style_glyph(
            panel: str,
            style_key: str,
            gx: float,
            gy: float,
            ms: float,
            z: int = 5,
            obs_r: float = 0.75,
        ) -> None:
            m_col, m_mk, m_filled, _ = MODEL_STYLE[style_key]
            ax.plot(
                [gx],
                [gy],
                marker=m_mk,
                ms=ms,
                mfc=m_col if m_filled else WHITE,
                mec=INK if m_filled else m_col,
                mew=LW_THIN,
                ls="none",
                zorder=z,
            )
            panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - obs_r, gy - obs_r, gx + obs_r, gy + obs_r)))

        card("key", "Models and controls", has_letter=False)

        ax.add_patch(Rectangle((5.4, 113.05), 2.6, 1.7, fc=FORBID_GRAY, ec="none", zorder=3))
        ax.plot([8.0, 8.0], [113.05, 114.75], color=C_NULL, lw=LW_MED, ls=(0, (2.2, 1.4)), solid_capstyle="butt", zorder=4)
        panel_obstacles["key"].append(("swatch:zone", (5.4, 113.05, 8.1, 114.75)))
        T("key", 9.2, 113.2, "R² ≤ strongest baseline", FS_SUB, INK)

        ax.plot([5.4, 8.0], [110.35, 110.35], color=MUTED, lw=LW_BAR, solid_capstyle="butt", zorder=4)
        panel_obstacles["key"].append(("swatch:cibar", (5.4, 110.05, 8.0, 110.65)))
        T("key", 9.2, 109.6, "95% CI of ΔR² (top axis)", FS_SUB, INK)

        for g_idx in range(4):
            head_title, _, _ = MODEL_GROUPS[g_idx]
            T("key", 5.4, BLOCKS[g_idx][2], head_title, FS_LABEL, INK, weight="bold")

        ax.add_patch(Rectangle((5.3, 34.55), 2.6, 1.7, fc=TRAIN_L, ec="none", zorder=3))
        panel_obstacles["key"].append(("swatch:shortcut_hdr", (5.3, 34.55, 7.9, 36.25)))
        draw_style_glyph("key", "NULL_SHORTCUT", 6.6, 35.4, ms=3.4, obs_r=0.55)
        T("key", 8.8, 34.6, MODEL_STYLE["NULL_SHORTCUT"][3], FS_SUB, INK)

        for m_key, m_lbl, ry, is_ctrl in row_defs:
            if not is_ctrl:
                draw_style_glyph("key", m_key, 6.6, ry, ms=3.6, obs_r=0.65)
            T("key", 8.8, ry - 0.8, m_lbl, FS_SUB, INK)
            if m_key == "FM2026_HostGuestFormula_RF":
                T("key", 38.2, ry - 0.8, "+T, pH", FS_SUB, MUTED, ha="right")

        ax.plot([5.4, 8.0], [8.55, 8.55], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
        ax.plot([6.7, 6.7], [8.00, 9.10], color=INK, lw=LW_MED, solid_capstyle="butt", zorder=4)
        panel_obstacles["key"].append(("swatch:eqtick", (5.4, 8.00, 8.0, 9.10)))
        T("key", 9.2, 7.9, "equal-block ΔR², 95% CI (d)", FS_SUB, INK)

        ax.add_patch(Rectangle((5.4, 5.05), 2.6, 1.7, fc=WHITE, ec=RULE, lw=LW_THIN, zorder=3))
        ax.plot([6.7], [5.9], marker="o", ms=2.2, mfc=INK, mec="none", mew=0.0, ls="none", zorder=4)
        panel_obstacles["key"].append(("swatch:win_dot", (5.4, 5.05, 8.0, 6.75)))
        T("key", 9.2, 5.2, "strongest block baseline (e)", FS_SUB, INK)

        card("abcd", title=None, has_letter=False)
        short_null_name = {"sim_knn_tuned": "k-NN", "additive": "additive"}
        n_eq_bars = 0
        clipped_eq_models: list[str] = []

        for p_key, reg, title, n_line, px0, px1, xlo, xhi, b_ticks in regimes:
            if abs((px1 - px0) / (xhi - xlo) - SCALE) > 1e-6:
                raise ValueError(f"Horizontal scale mismatch in panel {p_key}")

            def x_of(r2_v: float) -> float:
                return px0 + (r2_v - xlo) * SCALE

            sub_p = summ[(summ["regime"] == reg) & (summ["unit"] == "pooled")].set_index("model")
            bn_name = str(sub_p.loc["PAIR_RF", "best_null_seed0"])
            bn_val = float(sub_p.loc["PAIR_RF", "best_null_r2_mean"])
            x_line = x_of(bn_val)

            T("abcd", px0 + 0.1, 117.0, p_key, FS_LETTER, INK, weight="bold")
            T("abcd", px0 + 3.6, 117.0, title, FS_LABEL, INK, weight="bold")
            T("abcd", px0 + 0.1, 113.2, n_line, FS_SUB, MUTED)
            T("abcd", px0 + 0.1, 109.6, f"ΔR² over {short_null_name[bn_name]}", FS_SUB, MUTED)

            for b_lo, b_hi, _ in BLOCKS:
                ax.add_patch(Rectangle((px0, b_lo), px1 - px0, b_hi - b_lo, fc=WHITE, ec="none", zorder=1))
                if x_line > px0:
                    ax.add_patch(
                        Rectangle((px0, b_lo), min(x_line, px1) - px0, b_hi - b_lo, fc=FORBID_GRAY, ec="none", zorder=2)
                    )

            for _, _, ry, _ in row_defs:
                ax.plot([px0, px1], [ry, ry], color=GRID_GRAY, lw=LW_THIN, solid_capstyle="butt", zorder=2)

            ax.plot([px0, px1], [104.5, 104.5], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
            for dt in [-0.4, -0.2, 0.0, 0.2]:
                xt = x_line + dt * SCALE
                if px0 - 1e-6 <= xt <= px1 + 1e-6:
                    ax.plot([xt, xt], [104.5, 105.3], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
                    if dt in (-0.2, 0.0, 0.2):
                        tlbl = "0" if abs(dt) < 1e-9 else f"{dt:.1f}".replace("-", "−")
                        T("abcd", xt, 106.1, tlbl, FS_SUB, MUTED, ha="center")

            ax.plot([px0, px1], [10.9, 10.9], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
            for bt in b_ticks:
                xb = x_of(bt)
                ax.plot([xb, xb], [10.1, 10.9], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)
                blbl = f"{bt:.1f}".replace("-", "−")
                if blbl == "−0.0":
                    blbl = "0.0"
                T("abcd", xb, 7.9, blbl, FS_SUB, MUTED, ha="center")
            T("abcd", 0.5 * (px0 + px1), 5.2, "pooled R²", FS_SUB, MUTED, ha="center")

            ax.plot(
                [x_line, x_line],
                [10.9, 105.3],
                color=C_NULL,
                lw=LW_MED,
                ls=(0, (4.0, 2.4)),
                solid_capstyle="butt",
                zorder=3,
            )
            panel_obstacles["abcd"].append((f"dashed_null:{p_key}", (x_line - 0.15, 10.9, x_line + 0.15, 105.3)))

            for m_key, _, ry, is_ctrl in row_defs:
                val = get_r2(reg, m_key)
                if not np.isfinite(val):
                    T("abcd", x_line - 0.8, ry - 0.8, "not run", FS_SUB, MUTED, ha="right")
                    continue
                xm = x_of(val)
                if not (px0 + 0.8 <= xm <= px1 - 0.8):
                    raise ValueError(f"Marker out of bounds in {p_key} for {m_key}: xm={xm:.2f} vs [{px0},{px1}]")
                bar_info = get_margin_bar(reg, m_key)
                if bar_info is not None:
                    lo, hi, _ = bar_info
                    x_lo = x_line + lo * SCALE
                    x_hi = x_line + hi * SCALE
                    if not (x_lo >= px0 + 0.25 and x_hi <= px1 - 0.25):
                        raise ValueError(
                            f"CI bar out of bounds in {p_key} for {m_key}: [{x_lo:.2f}, {x_hi:.2f}] vs [{px0},{px1}]"
                        )
                    b_col = MODEL_STYLE[m_key][0]
                    ax.plot([x_lo, x_hi], [ry, ry], color=b_col, lw=LW_BAR, solid_capstyle="butt", zorder=4)
                    panel_obstacles["abcd"].append((f"bar:{p_key}:{m_key}", (x_lo, ry - 0.25, x_hi, ry + 0.25)))

                st_key = "NULL_SHORTCUT" if is_ctrl else m_key
                draw_style_glyph("abcd", st_key, xm, ry, ms=4.1 if is_ctrl else 4.35, z=5, obs_r=0.78)

                if m_key in ("Naive_50_50", "FM2026_HostGuestFormula_RF"):
                    margin_s = fmt(val - bn_val, 3, plus=True)
                    T("abcd", x_line - 0.8, ry - 0.8, margin_s, FS_SUB, INK, ha="right")

                if p_key == "d":
                    eq_v = eq_mean[m_key]
                    x_eq = x_line + eq_v * SCALE
                    if not (px0 + 0.6 <= x_eq <= px1 - 0.6):
                        raise ValueError(f"EQ tick out of bounds in d for {m_key}: x_eq={x_eq:.2f}")
                    eq_bar_info = get_eq_bar(m_key)
                    if eq_bar_info is not None:
                        eq_lo, eq_hi, _ = eq_bar_info
                        if not (eq_lo < eq_v < eq_hi):
                            raise ValueError(f"Equal-block CI does not bracket EQ for {m_key}: {eq_lo} < {eq_v} < {eq_hi}")
                        x_eq_lo_raw = x_line + eq_lo * SCALE
                        x_eq_hi = x_line + eq_hi * SCALE
                        if x_eq_hi > px1 - 0.25:
                            raise ValueError(f"Equal-block CI high bound out of range for {m_key}: {x_eq_hi:.2f}")
                        x_clip = px0 + 0.9
                        y_eq_bar = ry - 1.25
                        if x_eq_lo_raw < x_clip:
                            x_eq_lo = x_clip
                            clipped_eq_models.append(m_key)
                            ax.plot([x_clip], [y_eq_bar], marker="<", ms=2.6, mfc=MUTED, mec="none", mew=0.0, ls="none", zorder=5)
                        else:
                            x_eq_lo = x_eq_lo_raw
                        ax.plot([x_eq_lo, x_eq_hi], [y_eq_bar, y_eq_bar], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=4)
                        panel_obstacles["abcd"].append((f"eqbar:{m_key}", (x_eq_lo - 0.3, y_eq_bar - 0.25, x_eq_hi, y_eq_bar + 0.25)))
                        n_eq_bars += 1
                    ax.plot([x_eq, x_eq], [ry - 1.75, ry - 0.75], color=INK, lw=LW_MED, solid_capstyle="butt", zorder=5)
                    panel_obstacles["abcd"].append((f"eqtick:{m_key}", (x_eq - 0.15, ry - 1.75, x_eq + 0.15, ry - 0.75)))

        if n_eq_bars != 6 or clipped_eq_models != ["GINE"]:
            raise ValueError(f"Expected 6 equal-block CI bars with only GINE clipped, got {n_eq_bars}, clipped={clipped_eq_models}")

        card("e", "ΔR² in each block", has_letter=True)
        T("e", 134.4, 113.2, "strongest baseline R²", FS_SUB, MUTED)

        Y_BAR_BASE = 104.5
        BAR_SCALE = 9.0
        ax.plot([134.4, 166.5], [Y_BAR_BASE, Y_BAR_BASE], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=3)

        beyond_tiles: list[dict] = []
        n_tiles_drawn = 0
        n_win_dots = 0
        n_pos_beyond = 0

        for j, b_id in enumerate(block_order):
            tx0 = 134.4 + 2.7 * j
            tw = 2.4
            xc = tx0 + 0.5 * tw
            bh = max(0.0, env_bar_b[b_id]) * BAR_SCALE
            if bh > 0.02:
                ax.add_patch(Rectangle((tx0, Y_BAR_BASE), tw, bh, fc=MBAR_COL, ec="none", lw=0.0, zorder=2))
                panel_obstacles["e"].append((f"mbar:{b_id}", (tx0, Y_BAR_BASE, tx0 + tw, Y_BAR_BASE + bh)))

            for m_key, _, ry, is_ctrl in row_defs:
                v = tiles[(m_key, b_id)]
                ax.add_patch(
                    Rectangle(
                        (tx0, ry - 1.65),
                        tw,
                        3.3,
                        fc=div_color(v),
                        ec="none",
                        lw=0.0,
                        zorder=2,
                    )
                )
                n_tiles_drawn += 1
                if not is_ctrl and v > 0.30:
                    n_pos_beyond += 1
                if not is_ctrl and v < -0.30:
                    ax.plot([xc], [ry], marker="o", ms=2.0, mfc=WHITE, mec="none", mew=0.0, ls="none", zorder=5)
                    beyond_tiles.append({"model": m_key, "block": b_id, "value": round(v, 4)})
                elif is_ctrl and m_key == winner_modal[b_id]:
                    ax.plot([xc], [ry], marker="o", ms=2.2, mfc=INK, mec="none", mew=0.0, ls="none", zorder=5)
                    n_win_dots += 1

        if n_tiles_drawn != 240 or n_win_dots != 12 or len(beyond_tiles) != 10 or n_pos_beyond != 0:
            raise ValueError(
                f"Tile/dot check failed: tiles={n_tiles_drawn}, win_dots={n_win_dots}, neg_beyond={len(beyond_tiles)}, pos_beyond={n_pos_beyond}"
            )

        T("e", 134.4, 109.3, fmt(env_bar_b[block_order[0]], 2), FS_SUB, INK, ha="left")
        T("e", 166.5, 105.6, fmt(abs(env_bar_b[block_order[-1]]), 2), FS_SUB, INK, ha="right")

        CB_X0, CB_X1 = 134.4, 166.5
        CB_STEP = (CB_X1 - CB_X0) / 60.0
        for k_step in range(60):
            xk = CB_X0 + CB_STEP * k_step
            wk = CB_STEP + (0.04 if k_step < 59 else 0.0)
            vk = (-1.0 + 2.0 * (k_step + 0.5) / 60.0) * 0.30
            ax.add_patch(
                Rectangle(
                    (xk, 8.3),
                    wk,
                    1.4,
                    fc=div_color(vk),
                    ec="none",
                    lw=0.0,
                    antialiased=False,
                    zorder=3,
                )
            )
        panel_obstacles["e"].append(("colorbar", (CB_X0, 8.3, CB_X1, 9.7)))
        for xt, cb_lbl, cb_ha in [
            (CB_X0, "≤ −0.30", "left"),
            (0.5 * (CB_X0 + CB_X1), "0", "center"),
            (CB_X1, "≥ +0.30", "right"),
        ]:
            ax.plot([xt, xt], [7.6, 8.3], color=MUTED, lw=LW_THIN, solid_capstyle="butt", zorder=4)
            T("e", xt, 5.2, cb_lbl, FS_SUB, MUTED, ha=cb_ha)

        block_receipt_rows: list[dict] = []
        for m_key, _, _, _ in row_defs:
            eq_v = eq_mean[m_key]
            pm_v = pooled_margin_dc[m_key]
            eq_bar_info = get_eq_bar(m_key)
            ci_lo_v, ci_hi_v, ci_src = (
                (round(eq_bar_info[0], 6), round(eq_bar_info[1], 6), eq_bar_info[2])
                if eq_bar_info is not None
                else (None, None, None)
            )
            block_receipt_rows.append(
                {
                    "model": m_key,
                    "source": model_source[m_key],
                    "tiles": [round(tiles[(m_key, b)], 6) for b in range(12)],
                    "eq_mean": round(eq_v, 6),
                    "eq_min": round(min(eq_seed_vals[m_key]), 6),
                    "eq_max": round(max(eq_seed_vals[m_key]), 6),
                    "pos_min": min(pos_seed_vals[m_key]),
                    "pos_max": max(pos_seed_vals[m_key]),
                    "pooled_margin": round(pm_v, 6),
                    "ci_lo": ci_lo_v,
                    "ci_hi": ci_hi_v,
                    "ci_source": ci_src,
                }
            )

        fig.canvas.draw()
        g7_min_margin = 999.0
        for p_key, txts in panel_texts.items():
            cx0, cy0, cw, ch = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()))
                for t in txts
            ]
            for s_txt, bb in bboxes:
                m_obs = min(bb.x0 - cx0, (cx0 + cw) - bb.x1, bb.y0 - cy0, (cy0 + ch) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 card margin violation in panel {p_key} for '{s_txt}': "
                        f"bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f}) vs card=({cx0},{cy0},{cx0+cw},{cy0+ch})"
                    )
            for i_b in range(len(bboxes)):
                s1, b1 = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2, b2 = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in panel {p_key}: '{s1}' overlaps '{s2}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text-obstacle overlap in panel {p_key}: '{s1}' overlaps '{o_lbl}'")

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        if rev_dir.exists():
            (rev_dir / "fig3_data_receipt.json").write_text(
                json.dumps(
                    {
                        "architecture": "Topology_C_merged_fig3_fig4_single_20row_pass",
                        "canvas_mm": [W, H],
                        "scale_mm_per_r2": SCALE,
                        "g7_min_card_margin_mm": round(g7_min_margin, 3),
                        "best_ft": best_ft,
                        "strongest_baselines": null_check,
                        "bar_counts": bar_counts,
                        "printed_margins": {f"{k[0]}:{k[1]}": v for k, v in printed_margins.items()},
                        "pooled_rows": pooled_receipt_rows,
                        "block_order": block_order,
                        "n_per_block": n_per_block,
                        "envelope_mean_per_block": [round(env_bar_b[b], 6) for b in range(12)],
                        "envelope_mean_5seed": round(env_mean_5seed, 6),
                        "envelope_mean_seed0": round(env_mean_seed0, 6),
                        "winner_by_seed": {str(s): [win_sb[(s, b)] for b in range(12)] for s in range(5)},
                        "winner_modal": [winner_modal[b] for b in range(12)],
                        "rows": block_receipt_rows,
                        "beyond_scale_tiles": beyond_tiles,
                        "clipped_eq_ci_models": clipped_eq_models,
                        "counts": {
                            "tiles": n_tiles_drawn,
                            "win_dots": n_win_dots,
                            "beyond_neg_dots": len(beyond_tiles),
                            "colorbar_steps": 60,
                            "eq_bars": n_eq_bars,
                            "images": 0,
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

        save_fig(fig, "Figure_3", receipt)


def build_figure_4(receipt: dict) -> None:
    W, H = 172.0, 162.0
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 1.8, 6.6, 5.0
    FS_LETTER, FS_TITLE, FS_LABEL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_BAR = 0.50, 0.75, 1.00
    SCALE_A = 20.0
    SCALE_C = 22.0

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (2.5, 76.0, 82.0, 84.0),
        "c": (87.5, 76.0, 82.0, 84.0),
        "b": (2.5, 2.5, 167.0, 70.0),
    }

    rc_fig4 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    src_paths = {
        "low_sim_revised": BASE_RES / "low_sim_revised.csv",
        "predictions_revised_canonical": BASE_RES / "predictions_revised_canonical.parquet",
        "comp3d_low_sim_summary": PROTO_RES / "complementarity_3d" / "comp3d_low_sim_summary.csv",
        "proxy2d_preds": PROTO_RES / "complementarity_3d" / "proxy2d_preds.parquet",
        "comp3d_canonical_preds": PROTO_RES / "complementarity_3d" / "comp3d_canonical_preds.parquet",
        "comp3d_external_preds": PROTO_RES / "complementarity_3d" / "comp3d_external_preds.parquet",
        "comp3d_macrocycle_fidelity": PROTO_RES / "complementarity_3d" / "comp3d_macrocycle_fidelity.csv",
        "comp3d_paired_bootstrap": PROTO_RES / "complementarity_3d" / "comp3d_paired_bootstrap.csv",
        "blending_gating_internal_summary": PROTO_RES / "conformal_and_calibration" / "blending_gating_internal_summary.csv",
        "conformal_canonical_preds": PROTO_RES / "conformal_and_calibration" / "conformal_canonical_preds.parquet",
        "blending_gating_external_summary": PROTO_RES / "conformal_and_calibration" / "blending_gating_external_summary.csv",
        "fm_external_summary": PROTO_RES / "foundation_models" / "fm_external_summary.csv",
        "c1_franks_masson_external": PROTO_RES / "supramolecular_chemistry" / "c1_franks_masson_external.csv",
        "c3_macrocycle_open_pore_audit": PROTO_RES / "supramolecular_chemistry" / "c3_macrocycle_open_pore_audit.csv",
        "c3_open_pore_3d_internal": PROTO_RES / "supramolecular_chemistry" / "c3_open_pore_3d_internal.csv",
        "c3_open_pore_3d_external": PROTO_RES / "supramolecular_chemistry" / "c3_open_pore_3d_external.csv",
        "c3_open_pore_paired_bootstrap": PROTO_RES / "supramolecular_chemistry" / "c3_open_pore_paired_bootstrap.csv",
        "external_itc_harmonized": UPGRADE_ROOT / "02_prototypes" / "inputs" / "external_itc_harmonized.csv",
        "external_base_preds": PROTO_RES / "conformal_and_calibration" / "conformal_stage_cache" / "external_base_preds.npz",
    }

    ls_base = pd.read_csv(src_paths["low_sim_revised"])
    p2_ls = pd.read_csv(src_paths["comp3d_low_sim_summary"])
    p2_mac = pd.read_csv(src_paths["comp3d_macrocycle_fidelity"])
    p2_boot = pd.read_csv(src_paths["comp3d_paired_bootstrap"])
    p3_int = pd.read_csv(src_paths["blending_gating_internal_summary"])
    p3_ext = pd.read_csv(src_paths["blending_gating_external_summary"])
    p1_ext = pd.read_csv(src_paths["fm_external_summary"])
    p4_c1_ext = pd.read_csv(src_paths["c1_franks_masson_external"])
    p4_mac = pd.read_csv(src_paths["c3_macrocycle_open_pore_audit"])
    p4_c3_int = pd.read_csv(src_paths["c3_open_pore_3d_internal"])
    p4_c3_ext = pd.read_csv(src_paths["c3_open_pore_3d_external"])
    p4_c3_boot = pd.read_csv(src_paths["c3_open_pore_paired_bootstrap"])
    ext_raw = pd.read_csv(src_paths["external_itc_harmonized"])
    ext_df = ext_raw[~ext_raw["is_repackaged_sampl6_9"].astype(bool)].reset_index(drop=True)
    npz_ext = np.load(src_paths["external_base_preds"], allow_pickle=True)

    def single_val(df_sub: pd.DataFrame, col: str, ctx: str) -> float:
        if len(df_sub) != 1:
            raise ValueError(f"Expected 1 row for {ctx}, got {len(df_sub)}")
        return float(df_sub[col].iloc[0])

    pcan = pd.read_parquet(src_paths["predictions_revised_canonical"])
    dc_can = pcan[pcan["regime"] == "double_cold"].copy()
    sim_ref = dc_can[(dc_can["model"] == "PAIR_RF") & (dc_can["seed"] == 0)][
        ["fold_index", "row_index", "max_pair_sim", "y_true"]
    ].sort_values(["fold_index", "row_index"]).reset_index(drop=True)
    sim_ref["grp"] = pd.cut(
        sim_ref["max_pair_sim"],
        bins=[-0.01, 0.4, 0.6, 1.01],
        labels=["<0.4", "0.4-0.6", ">=0.6"],
        right=False,
    ).astype(str)
    grp_counts = sim_ref["grp"].value_counts().to_dict()
    if [grp_counts.get("<0.4", 0), grp_counts.get("0.4-0.6", 0), grp_counts.get(">=0.6", 0)] != [220, 665, 831]:
        raise ValueError(f"D1 failed: stratum counts {grp_counts}")

    p2_2d = pd.read_parquet(src_paths["proxy2d_preds"])
    dc_2d = p2_2d[(p2_2d["regime"] == "double_cold") & (p2_2d["model"] == "2D_PackingElecProxy_RF")].copy()
    p2_3d_can = pd.read_parquet(src_paths["comp3d_canonical_preds"])
    dc_vac = p2_3d_can[(p2_3d_can["regime"] == "double_cold") & (p2_3d_can["model"] == "3D_FullComp_RF")].copy()
    p3_can = pd.read_parquet(src_paths["conformal_canonical_preds"])
    dc_bl = p3_can[(p3_can["regime"] == "double_cold") & (p3_can["model"] == "Naive_50_50")].copy()

    dc_c3_folds = p4_c3_int[
        (p4_c3_int["record_type"] == "fold")
        & (p4_c3_int["regime"] == "double_cold")
        & (p4_c3_int["model"] == "3D_OpenPore_FullComp_RF")
    ]
    if len(dc_c3_folds) != 12:
        raise ValueError(f"Expected 12 double-cold folds for 3D_OpenPore_FullComp_RF, got {len(dc_c3_folds)}")
    c3_chunks = []
    for _, r_f in dc_c3_folds.iterrows():
        fi = int(str(r_f["fold_id"]).split("_")[-1])
        f_rows = sim_ref[sim_ref["fold_index"] == fi].sort_values("row_index")
        seed_arrs = json.loads(str(r_f["seed_predictions_log10_Ka"]))
        for s_idx, arr in enumerate(seed_arrs):
            c3_chunks.append(
                pd.DataFrame(
                    {
                        "fold_index": fi,
                        "row_index": f_rows["row_index"].to_numpy(),
                        "seed": s_idx,
                        "model": "3D_OpenPore_FullComp_RF",
                        "y_pred": np.asarray(arr, dtype=np.float64),
                    }
                )
            )
    dc_op = pd.concat(c3_chunks, ignore_index=True)

    keep_can = dc_can[
        dc_can["model"].isin(["PAIR_RF", "XGB_pair", "AttentiveFP", "GINE", *NULL_ORDER])
    ][["fold_index", "row_index", "seed", "model", "y_pred"]]
    keep_2d = dc_2d[["fold_index", "row_index", "seed", "model", "y_pred"]]
    keep_vac = dc_vac[["fold_index", "row_index", "seed", "model", "y_pred"]]
    if "fold_index" not in dc_bl.columns:
        dc_bl = dc_bl.copy()
        dc_bl["fold_index"] = dc_bl["fold_id"].astype(str).str.split("_").str[-1].astype(int)
    keep_bl = dc_bl[["fold_index", "row_index", "seed", "model", "y_pred"]]

    all_strata_preds = pd.concat([keep_can, keep_2d, keep_vac, keep_bl, dc_op], ignore_index=True).merge(
        sim_ref[["fold_index", "row_index", "y_true", "max_pair_sim", "grp"]],
        on=["fold_index", "row_index"],
        how="inner",
    )

    stratum_stats: dict[tuple[str, str], tuple[float, float]] = {}
    stratum_maes: dict[tuple[str, str], float] = {}
    for (g_k, m_k), sub_gm in all_strata_preds.groupby(["grp", "model"]):
        seed_r2s = [
            r2_std(gs["y_true"].to_numpy(), gs["y_pred"].to_numpy())
            for _, gs in sub_gm.groupby("seed")
        ]
        seed_maes = [
            KCAL * float(np.mean(np.abs(gs["y_true"].to_numpy() - gs["y_pred"].to_numpy())))
            for _, gs in sub_gm.groupby("seed")
        ]
        stratum_stats[(str(g_k), str(m_k))] = (float(np.mean(seed_r2s)), float(np.std(seed_r2s, ddof=1)))
        stratum_maes[(str(g_k), str(m_k))] = float(np.mean(seed_maes))

    rf_stratum_maes_round = [round(stratum_maes[(g_k, "PAIR_RF")], 2) for g_k in ("<0.4", "0.4-0.6", ">=0.6")]
    if rf_stratum_maes_round != [1.54, 1.59, 1.66]:
        raise ValueError(f"Expected PAIR_RF stratum MAEs [1.54, 1.59, 1.66], got {rf_stratum_maes_round}")

    op_lt04 = stratum_stats[("<0.4", "3D_OpenPore_FullComp_RF")][0]
    if round(op_lt04, 3) != 0.371:
        raise ValueError(f"Open-pore s<0.4 R2 mismatch: {op_lt04}")

    stratum_baselines: dict[str, tuple[str, float, list[str]]] = {}
    for g_k in ("<0.4", "0.4-0.6", ">=0.6"):
        sub_g = all_strata_preds[(all_strata_preds["grp"] == g_k) & (all_strata_preds["model"].isin(NULL_ORDER))]
        seed_winners = []
        seed_max_nulls = []
        for s_idx in range(5):
            sub_gs = sub_g[sub_g["seed"] == s_idx]
            vals_n = {
                nm: r2_std(
                    sub_gs[sub_gs["model"] == nm]["y_true"].to_numpy(),
                    sub_gs[sub_gs["model"] == nm]["y_pred"].to_numpy(),
                )
                for nm in NULL_ORDER
            }
            w_nm = max(vals_n, key=vals_n.get)
            seed_winners.append(w_nm)
            seed_max_nulls.append(vals_n[w_nm])
        stratum_baselines[g_k] = (seed_winners[0], float(np.mean(seed_max_nulls)), seed_winners)

    rolling_profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for m_roll in ("PAIR_RF", "AttentiveFP", "guest_only_RF"):
        sub_m = (
            all_strata_preds[all_strata_preds["model"] == m_roll]
            .groupby(["fold_index", "row_index"], as_index=False)
            .agg({"y_pred": "mean", "y_true": "first", "max_pair_sim": "first"})
            .sort_values(["max_pair_sim", "fold_index", "row_index"])
            .reset_index(drop=True)
        )
        xs_r = sub_m["max_pair_sim"].to_numpy(dtype=np.float64)
        er_r = KCAL * np.abs(sub_m["y_pred"].to_numpy(dtype=np.float64) - sub_m["y_true"].to_numpy(dtype=np.float64))
        ser = pd.Series(er_r)
        med_r = ser.rolling(151, center=True, min_periods=61).median().to_numpy(dtype=np.float64)
        q25_r = ser.rolling(151, center=True, min_periods=61).quantile(0.25).to_numpy(dtype=np.float64)
        q75_r = ser.rolling(151, center=True, min_periods=61).quantile(0.75).to_numpy(dtype=np.float64)
        grid_s = np.linspace(float(xs_r.min()), float(xs_r.max()), 90)
        idx_g = np.linspace(0, len(xs_r) - 1, 90).round().astype(int)
        rolling_profiles[m_roll] = (xs_r[idx_g], med_r[idx_g], q25_r[idx_g], q75_r[idx_g])

    fm_ext81 = p1_ext[
        (p1_ext["train_regime"] == "full_suprabench_2383")
        & (p1_ext["external_cohort"] == "ext_itc_pair_disjoint_all_81")
        & (p1_ext["is_foundation_model"].astype(bool))
    ]
    best_ext_fm = str(fm_ext81.sort_values("r2_mean", ascending=False)["model"].iloc[0])
    if best_ext_fm != "MoLFormer_XL_Ridge":
        raise ValueError(f"D5 failed: best_ext_fm={best_ext_fm}")

    def get_ext_stat(coh_k: str, m_k: str) -> tuple[float, float]:
        if m_k in ("PAIR_RF", "Naive_50_50", "AttentiveFP"):
            sub_e = p3_ext[
                (p3_ext["train_regime"] == "full_suprabench_2383")
                & (p3_ext["external_cohort"] == coh_k)
                & (p3_ext["model"] == m_k)
            ]
            return single_val(sub_e, "r2_mean", f"p3e:{coh_k}:{m_k}"), single_val(sub_e, "r2_sd", f"p3esd:{coh_k}:{m_k}")
        if m_k == "MoLFormer_XL_Ridge":
            sub_e = p1_ext[
                (p1_ext["train_regime"] == "full_suprabench_2383")
                & (p1_ext["external_cohort"] == coh_k)
                & (p1_ext["model"] == m_k)
            ]
            r2m = single_val(sub_e, "r2_mean", f"p1e:{coh_k}:{m_k}")
            sd_e = 0.0 if abs(single_val(sub_e, "r2_max", "p1hi") - single_val(sub_e, "r2_min", "p1lo")) < 1e-9 else float(sub_e.get("r2_sd", pd.Series([0.0])).iloc[0])
            return r2m, sd_e
        if m_k == "FM2026_HostGuestFormula_RF":
            sub_e = p4_c1_ext[
                (p4_c1_ext["record_type"] == "cohort")
                & (p4_c1_ext["train_regime"] == "full_suprabench_2383")
                & (p4_c1_ext["external_cohort"] == coh_k)
                & (p4_c1_ext["model"] == m_k)
            ]
            r2m = single_val(sub_e, "r2", f"p4c1:{coh_k}:{m_k}")
            sr = json.loads(str(sub_e["seed_r2s_json"].iloc[0])) if "seed_r2s_json" in sub_e.columns and pd.notna(sub_e["seed_r2s_json"].iloc[0]) else [r2m] * 5
            return r2m, float(np.std(sr, ddof=1)) if len(sr) > 1 else 0.0
        if m_k in ("2D_PackingElecProxy_RF", "3D_OpenPore_FullComp_RF"):
            sub_e = p4_c3_ext[
                (p4_c3_ext["record_type"] == "cohort")
                & (p4_c3_ext["train_regime"] == "full_suprabench_2383")
                & (p4_c3_ext["external_cohort"] == coh_k)
                & (p4_c3_ext["model"] == m_k)
            ]
            r2m = single_val(sub_e, "r2", f"p4c3:{coh_k}:{m_k}")
            sr = json.loads(str(sub_e["seed_r2s_json"].iloc[0])) if "seed_r2s_json" in sub_e.columns and pd.notna(sub_e["seed_r2s_json"].iloc[0]) else [r2m] * 5
            return r2m, float(np.std(sr, ddof=1)) if len(sr) > 1 else 0.0
        raise KeyError(m_k)

    itc_mask = (ext_df["assay_technique"] == "ITC").to_numpy()
    itc_idx = np.flatnonzero(itc_mask)
    dj81_mask = itc_mask & ext_df["strictly_pair_disjoint_leakproof"].astype(bool).to_numpy()
    mod21_mask = itc_mask & (
        ((ext_df["subchallenge"] == "SAMPL7_CD") & (~ext_df["host_code"].isin(["bCD", "beta-CD"])))
        | (ext_df["subchallenge"] == "SAMPL9_HbCD")
    ).to_numpy()
    if int(dj81_mask.sum()) != 81 or int(mod21_mask.sum()) != 21 or int((dj81_mask & mod21_mask).sum()) != 21:
        raise ValueError("External ITC 81/21 mask mismatch")

    y_ext_208 = ext_df["log10_Ka_std"].to_numpy(dtype=np.float64)
    rf_ext_5 = npz_ext["full_suprabench_2383__PAIR_RF"].astype(np.float64)
    afp_ext_5 = npz_ext["full_suprabench_2383__AttentiveFP"].astype(np.float64)
    bl_ext_5 = 0.5 * rf_ext_5 + 0.5 * afp_ext_5

    p2_ext_df = pd.read_parquet(src_paths["comp3d_external_preds"])
    p2_ext_full = p2_ext_df[p2_ext_df["train_regime"] == "full_suprabench_2383"]
    proxy_ext_5 = p2_ext_full[p2_ext_full["model"] == "2D_PackingElecProxy_RF"].pivot(index="seed", columns="external_row_index", values="y_pred").sort_index().to_numpy(dtype=np.float64)
    vac_ext_5 = p2_ext_full[p2_ext_full["model"] == "3D_FullComp_RF"].pivot(index="seed", columns="external_row_index", values="y_pred").sort_index().to_numpy(dtype=np.float64)

    def load_p4_ext_5(mdl_nm: str) -> np.ndarray:
        rr = p4_c3_ext[(p4_c3_ext["record_type"] == "refit") & (p4_c3_ext["fold_id"] == "full_suprabench_2383") & (p4_c3_ext["model"] == mdl_nm)].iloc[0]
        a178 = np.asarray(json.loads(str(rr["seed_predictions_log10_Ka"])), dtype=np.float64)
        out = np.full((5, 208), np.nan, dtype=np.float64)
        out[:, itc_idx] = a178
        return out

    open20_ext_5 = load_p4_ext_5("3D_OpenPore_FullComp_RF")
    sdf_ext_5 = load_p4_ext_5("3D_DepositedSDF_FullComp_RF")

    dg_true_81 = -KCAL * y_ext_208[dj81_mask]
    dg_pred_bl_81 = -KCAL * np.mean(bl_ext_5[:, dj81_mask], axis=0)
    fam_81 = ext_df.loc[dj81_mask, "host_family"].astype(str).to_numpy()
    is_mod_81 = mod21_mask[dj81_mask]

    dg_true_21 = -KCAL * y_ext_208[mod21_mask]
    mod21_res: dict[str, np.ndarray] = {
        "Naive_50_50": (-KCAL * np.mean(bl_ext_5[:, mod21_mask], axis=0)) - dg_true_21,
        "AttentiveFP": (-KCAL * np.mean(afp_ext_5[:, mod21_mask], axis=0)) - dg_true_21,
        "PAIR_RF": (-KCAL * np.mean(rf_ext_5[:, mod21_mask], axis=0)) - dg_true_21,
        "2D_PackingElecProxy_RF": (-KCAL * np.mean(proxy_ext_5[:, mod21_mask], axis=0)) - dg_true_21,
    }

    rng_boot = np.random.default_rng(20261210)
    err_proxy_81 = KCAL * np.mean(np.abs(proxy_ext_5[:, dj81_mask] - y_ext_208[None, dj81_mask]), axis=0)
    ext_dmae_cis: dict[str, tuple[float, float, float]] = {}
    for st_k, arr_3d in [("vac", vac_ext_5), ("open20", open20_ext_5), ("sdf", sdf_ext_5)]:
        err_3d = KCAL * np.mean(np.abs(arr_3d[:, dj81_mask] - y_ext_208[None, dj81_mask]), axis=0)
        diff_81 = err_3d - err_proxy_81
        pt_d = float(np.mean(diff_81))
        b_idx = rng_boot.integers(0, 81, size=(3000, 81))
        b_means = np.mean(diff_81[b_idx], axis=1)
        ext_dmae_cis[st_k] = (pt_d, float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5)))

    sub_p4_dc_op = p4_c3_boot[
        (p4_c3_boot["stratum"] == "double_cold_all_1716")
        & (p4_c3_boot["aggregation"] == "pooled")
        & (p4_c3_boot["model"] == "3D_OpenPore_FullComp_RF")
        & (p4_c3_boot["comparator"] == "2D_PackingElecProxy_RF")
    ]
    dc_op_dmae = (
        single_val(sub_p4_dc_op, "delta_mae_kcal_mol", "dc_op_dmae"),
        single_val(sub_p4_dc_op, "delta_mae_ci95_lo_kcal_mol", "dc_op_lo"),
        single_val(sub_p4_dc_op, "delta_mae_ci95_hi_kcal_mol", "dc_op_hi"),
    )
    if (round(dc_op_dmae[0], 3), round(dc_op_dmae[1], 3), round(dc_op_dmae[2], 3)) != (0.028, -0.034, 0.084):
        raise ValueError(f"Expected double-cold M<=20 dMAE +0.028 [-0.034, +0.084], got {dc_op_dmae}")

    dc_2d_mae_row = (
        all_strata_preds[all_strata_preds["model"] == "2D_PackingElecProxy_RF"]
        .assign(ae=lambda d: KCAL * np.abs(d["y_pred"] - d["y_true"]))
        .groupby(["fold_index", "row_index"])["ae"]
        .mean()
    )
    dc_vac_mae_row = (
        all_strata_preds[all_strata_preds["model"] == "3D_FullComp_RF"]
        .assign(ae=lambda d: KCAL * np.abs(d["y_pred"] - d["y_true"]))
        .groupby(["fold_index", "row_index"])["ae"]
        .mean()
    )
    diff_dc_vac = (dc_vac_mae_row - dc_2d_mae_row).to_numpy(dtype=np.float64)
    b_dc = rng_boot.integers(0, len(diff_dc_vac), size=(3000, len(diff_dc_vac)))
    b_dc_m = np.mean(diff_dc_vac[b_dc], axis=1)
    dc_vac_dmae = (float(np.mean(diff_dc_vac)), float(np.percentile(b_dc_m, 2.5)), float(np.percentile(b_dc_m, 97.5)))

    fig5_ren_dir = FIG5_RENDER_DIR
    ren_rec5 = json.loads((fig5_ren_dir / "render_receipt.json").read_text(encoding="utf-8"))
    coord_rec5 = json.loads((fig5_ren_dir.parent / "3d_inputs" / "coordinates_receipt_fig5.json").read_text(encoding="utf-8"))
    rec5_items = {it["name"]: it for it in ren_rec5["items"]}
    field_used = float(rec5_items["fig5_bcd_vac_vdw_all"]["height_A"])
    mm_per_A = (504.0 * 25.4 / DPI) / field_used

    tile_arrays: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    tile_receipt_rows: list[dict] = []
    slug_to_hcode = {"bcd": "beta-CD", "cb7": "CB[7]"}
    st_to_gkey = {"vac": "vac_1conf", "open20": "open_m20", "sdf": "taproom_sdf"}
    for slug in ("bcd", "cb7"):
        for st_tag in ("vac", "open20", "sdf"):
            nm_t = f"fig5_{slug}_{st_tag}_vdw_all"
            it_t = rec5_items[nm_t]
            p_png = fig5_ren_dir / it_t["png"]
            sha_t = hashlib.sha256(p_png.read_bytes()).hexdigest()
            if sha_t != it_t["png_sha256"] or list(it_t["px"]) != [504, 504] or float(it_t["height_A"]) != field_used:
                raise ValueError(f"Tile integrity failed on {nm_t}")
            arr_t = np.asarray(Image.open(p_png).convert("RGBA"))
            d_t = float(coord_rec5["geometry"][slug_to_hcode[slug]][st_to_gkey[st_tag]]["axis_free_diameter_A"])
            tile_arrays[(slug, st_tag)] = (arr_t, d_t)
            tile_receipt_rows.append({"name": nm_t, "px": [504, 504], "png_sha256": sha_t, "diameter_A": round(d_t, 4)})

    h_rows_p4 = p4_mac[(p4_mac["record_type"] == "host") & (p4_mac["regime"] == "Ensemble20_OpenPore_LowEnergy")]
    smi_to_host6 = dict(zip(h_rows_p4["active_smiles"], h_rows_p4["host"]))
    hc_all = p4_mac[p4_mac["record_type"] == "host_conformer"].copy()
    hc_6 = hc_all[hc_all["active_smiles"].isin(smi_to_host6)].copy()
    hc_6["host6"] = hc_6["active_smiles"].map(smi_to_host6)
    hc_6["d_free"] = pd.to_numeric(hc_6["axis_free_diameter_A"], errors="coerce")
    hc_6["E_num"] = pd.to_numeric(hc_6["E_kcal_mol"], errors="coerce")
    hc_6["dE"] = hc_6.groupby("active_smiles")["E_num"].transform(lambda s: s - s.min())

    def de_color(de_val: float) -> tuple[float, float, float]:
        t = float(np.clip(de_val / 30.0, 0.0, 1.0))
        c_lo = np.array([18, 38, 79], dtype=float) / 255.0
        c_mid = np.array([90, 135, 186], dtype=float) / 255.0
        c_hi = np.array([159, 176, 199], dtype=float) / 255.0
        rgb = (1.0 - 2.0 * t) * c_lo + 2.0 * t * c_mid if t <= 0.5 else (2.0 - 2.0 * t) * c_mid + (2.0 * t - 1.0) * c_hi
        return (float(rgb[0]), float(rgb[1]), float(rgb[2]))

    with plt.rc_context(rc_fig4):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
            rot: float = 0.0,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, rotation=rot, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def draw_style_glyph(
            panel: str,
            style_key: str,
            gx: float,
            gy: float,
            ms: float,
            z: int = 5,
            obs_r: float = 0.60,
        ) -> None:
            m_col, m_mk, m_filled, _ = MODEL_STYLE[style_key]
            ax.plot(
                [gx],
                [gy],
                marker=m_mk,
                ms=ms,
                mfc=m_col if m_filled else WHITE,
                mec=INK if m_filled else m_col,
                mew=LW_THIN,
                ls="none",
                zorder=z,
            )
            if obs_r > 0:
                panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - obs_r, gy - obs_r, gx + obs_r, gy + obs_r)))

        card("a", "Double-cold error and R² across similarity")
        s_x0, s_x1 = 27.5, 81.5
        s_min_v, s_max_v = 0.14, 1.00

        def xs_sim(sv: float) -> float:
            return s_x0 + (sv - s_min_v) / (s_max_v - s_min_v) * (s_x1 - s_x0)

        hy0, hy1 = 145.0, 149.2
        sims_all = sim_ref["max_pair_sim"].to_numpy(dtype=np.float64)
        bins_h = np.linspace(s_min_v, s_max_v, 25)
        cnts_h, _ = np.histogram(sims_all, bins=bins_h)
        cmax_h = float(max(cnts_h.max(), 1))
        for bi in range(len(cnts_h)):
            bx0_h, bx1_h = xs_sim(float(bins_h[bi])), xs_sim(float(bins_h[bi + 1]))
            bh_h = (hy1 - hy0) * (float(cnts_h[bi]) / cmax_h)
            if bh_h > 0.05:
                ax.add_patch(Rectangle((bx0_h, hy0), bx1_h - bx0_h - 0.15, bh_h, fc=TRAIN_LIGHT, ec="none", zorder=2))
        ax.plot([s_x0, s_x1], [hy0, hy0], color=RULE_COL, lw=LW_THIN, zorder=3)
        T("a", 25.8, hy0 + 0.8, "count", FS_SUB, MUTED, ha="right")
        T("a", 0.5 * (s_x0 + xs_sim(0.4)), 150.4, "<0.4 (220)", FS_SUB, INK, ha="center")
        T("a", 0.5 * (xs_sim(0.4) + xs_sim(0.6)), 150.4, "0.4–0.6 (665)", FS_SUB, INK, ha="center")
        T("a", 0.5 * (xs_sim(0.6) + s_x1), 150.4, "≥0.6 (831)", FS_SUB, INK, ha="center")

        ey0, ey1 = 117.5, 142.5
        emax_v = 4.0

        def ys_err(ev: float) -> float:
            return ey0 + (ev / emax_v) * (ey1 - ey0)

        for sv_cut in (0.4, 0.6):
            xc_s = xs_sim(sv_cut)
            ax.plot([xc_s, xc_s], [ey0, hy1], color=RULE_COL, lw=LW_THIN, ls=(0, (2.2, 1.4)), zorder=2)
        for etk in (0.0, 1.0, 2.0, 3.0, 4.0):
            ye_t = ys_err(etk)
            ax.plot([s_x0, s_x1], [ye_t, ye_t], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            ax.plot([s_x0 - 0.8, s_x0], [ye_t, ye_t], color=MUTED, lw=LW_THIN, zorder=3)
            T("a", s_x0 - 1.4, ye_t - 0.75, f"{int(etk)}", FS_SUB, MUTED, ha="right")
        ax.plot([s_x0, s_x0], [ey0, ey1], color=MUTED, lw=LW_THIN, zorder=3)
        ax.plot([s_x0, s_x1], [ey0, ey0], color=MUTED, lw=LW_THIN, zorder=3)
        for stk in (0.2, 0.4, 0.6, 0.8, 1.0):
            xst = xs_sim(stk)
            ax.plot([xst, xst], [ey0 - 0.8, ey0], color=MUTED, lw=LW_THIN, zorder=3)
            T("a", xst, ey0 - 3.0, f"{stk:.1f}", FS_SUB, MUTED, ha="center")
        T("a", 18.8, 0.5 * (ey0 + ey1), "|ΔG° error| (kcal/mol)", FS_SUB, MUTED, ha="center", va="center", rot=90.0)
        T("a", 0.5 * (s_x0 + s_x1), ey0 - 6.0, "max training Tanimoto similarity s (rolling median, IQR)", FS_SUB, MUTED, ha="center")

        for m_rl, col_rl, fill_rl, ls_rl, lw_rl in [
            ("guest_only_RF", C_NULL, None, (0, (3.2, 2.0)), LW_MED),
            ("AttentiveFP", C_AFP, "#F7DFBE", "-", LW_BAR),
            ("PAIR_RF", C_DESC, "#C9DCF2", "-", LW_BAR),
        ]:
            gx_r, gmed, gq25, gq75 = rolling_profiles[m_rl]
            px_r = [xs_sim(float(v)) for v in gx_r]
            py_m = [ys_err(float(np.clip(v, 0.0, emax_v))) for v in gmed]
            if fill_rl is not None:
                py_lo = [ys_err(float(np.clip(v, 0.0, emax_v))) for v in gq25]
                py_hi = [ys_err(float(np.clip(v, 0.0, emax_v))) for v in gq75]
                poly_pts = list(zip(px_r, py_lo)) + list(zip(reversed(px_r), reversed(py_hi)))
                ax.add_patch(Polygon(poly_pts, closed=True, fc=fill_rl, ec="none", alpha=0.55, zorder=2))
            ax.plot(px_r, py_m, color=col_rl, lw=lw_rl, ls=ls_rl, zorder=4)

        T("a", 28.8, 139.6, "Guest-only", FS_SUB, C_NULL)
        T("a", 44.2, 139.6, "AttentiveFP", FS_SUB, AFP_TEXT)
        T("a", 63.5, 139.6, "Descriptor-RF", FS_SUB, C_DESC)

        rows_a = [
            "2D_PackingElecProxy_RF",
            "3D_OpenPore_FullComp_RF",
            "Naive_50_50",
            "PAIR_RF",
            "XGB_pair",
            "AttentiveFP",
            "GINE",
        ]
        short_a_map = {
            "2D_PackingElecProxy_RF": "2D packing proxy",
            "Naive_50_50": "50/50 Blend",
        }
        row_ys_a = [105.4 - 3.2 * i for i in range(7)]
        for m_k, ry in zip(rows_a, row_ys_a):
            draw_style_glyph("a", m_k, 5.6, ry, ms=3.4, obs_r=0.50)
            T("a", 7.6, ry - 0.75, short_a_map.get(m_k, MODEL_STYLE[m_k][3]), FS_SUB, INK)

        blocks_a = [
            ("A1", "<0.4", 27.5, 42.1, -0.28, 0.45, [0.0, 0.3]),
            ("A2", "0.4-0.6", 46.5, 53.3, 0.14, 0.48, [0.2, 0.4]),
            ("A3", ">=0.6", 62.5, 70.3, 0.05, 0.44, [0.2, 0.4]),
        ]
        yb0_a, yb1_a = 84.4, 107.2
        panel_a_receipt = []
        for b_id, g_k, px0, px1, r_lo, r_hi, ticks_a in blocks_a:
            sc_blk = (px1 - px0) / (r_hi - r_lo)
            bn_nm, bn_v, _ = stratum_baselines[g_k]
            x_bn = px0 + (bn_v - r_lo) * sc_blk
            if x_bn > px0:
                ax.add_patch(Rectangle((px0, yb0_a), min(x_bn, px1) - px0, yb1_a - yb0_a, fc=FORBID_GRAY, ec="none", zorder=1))
            ax.plot([x_bn, x_bn], [yb0_a, yb1_a], color=C_NULL, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
            ax.plot([px0, px1], [yb0_a, yb0_a], color=MUTED, lw=LW_THIN, zorder=3)
            for tk in ticks_a:
                xt = px0 + (tk - r_lo) * sc_blk
                ax.plot([xt, xt], [yb0_a - 0.8, yb0_a], color=MUTED, lw=LW_THIN, zorder=3)
                T("a", xt, yb0_a - 2.8, f"{tk:.1f}", FS_SUB, MUTED, ha="center")
            for m_k, ry in zip(rows_a, row_ys_a):
                ax.plot([px0, px1], [ry, ry], color=GRID_GRAY, lw=LW_THIN, zorder=1)
                mv, sd_v = stratum_stats[(g_k, m_k)]
                xm = px0 + (mv - r_lo) * sc_blk
                xw0 = max(px0 + 0.1, px0 + (mv - sd_v - r_lo) * sc_blk)
                xw1 = min(px1 - 0.1, px0 + (mv + sd_v - r_lo) * sc_blk)
                ax.plot([xw0, xw1], [ry, ry], color=MUTED, lw=LW_THIN, zorder=4)
                draw_style_glyph("a", m_k, xm, ry, ms=3.8, z=5, obs_r=0.55)
                panel_a_receipt.append({"stratum": g_k, "model": m_k, "r2_mean": round(mv, 6), "r2_sd": round(sd_v, 6), "mae_kcal": round(stratum_maes[(g_k, m_k)], 4)})
        T("a", 49.0, 78.2, "stratum pooled R² (shaded: ≤ strongest baseline)", FS_SUB, MUTED, ha="center")

        card("c", "Zero-shot external ITC transfer")
        sc_x0, sc_x1 = 99.0, 131.0
        sc_y0, sc_y1 = 118.0, 150.0
        dg_lo, dg_hi = -19.5, 0.0

        def x_sc(v: float) -> float:
            return sc_x0 + (v - dg_lo) / (dg_hi - dg_lo) * (sc_x1 - sc_x0)

        def y_sc(v: float) -> float:
            return sc_y0 + (v - dg_lo) / (dg_hi - dg_lo) * (sc_y1 - sc_y0)

        band_pts = [
            (x_sc(dg_lo), y_sc(dg_lo + 1.0)),
            (x_sc(dg_hi - 1.0), y_sc(dg_hi)),
            (x_sc(dg_hi), y_sc(dg_hi)),
            (x_sc(dg_hi), y_sc(dg_hi - 1.0)),
            (x_sc(dg_lo + 1.0), y_sc(dg_lo)),
            (x_sc(dg_lo), y_sc(dg_lo)),
        ]
        ax.add_patch(Polygon(band_pts, closed=True, fc=ACCEPT_BG, ec="none", zorder=1))
        ax.plot([sc_x0, sc_x1], [sc_y0, sc_y1], color=INK, lw=LW_MED, zorder=2)
        ax.add_patch(Rectangle((sc_x0, sc_y0), sc_x1 - sc_x0, sc_y1 - sc_y0, fc="none", ec=RULE_COL, lw=LW_THIN, zorder=3))
        for dtk in (-15, -10, -5, 0):
            xt_s, yt_s = x_sc(float(dtk)), y_sc(float(dtk))
            ax.plot([xt_s, xt_s], [sc_y0 - 0.8, sc_y0], color=MUTED, lw=LW_THIN, zorder=3)
            ax.plot([sc_x0 - 0.8, sc_x0], [yt_s, yt_s], color=MUTED, lw=LW_THIN, zorder=3)
            lbl_d = "0" if dtk == 0 else f"−{abs(dtk)}"
            T("c", xt_s, sc_y0 - 3.0, lbl_d, FS_SUB, MUTED, ha="center")
            T("c", sc_x0 - 1.3, yt_s - 0.75, lbl_d, FS_SUB, MUTED, ha="right")
        T("c", 90.3, 0.5 * (sc_y0 + sc_y1), "predicted ΔG°", FS_SUB, MUTED, ha="center", va="center", rot=90.0)
        T("c", 0.5 * (sc_x0 + sc_x1), sc_y0 - 6.0, "measured ΔG° (n = 81, kcal/mol)", FS_SUB, MUTED, ha="center")
        T("c", sc_x0 + 1.4, sc_y1 - 3.2, "50/50 Blend", FS_SUB, C_BLEND, weight="bold")
        T("c", sc_x0 + 1.4, sc_y1 - 6.0, "±1 kcal/mol", FS_SUB, MUTED)

        fam_mk_map = {
            "cucurbituril": ("^", INK, WHITE),
            "cyclodextrin": ("o", VALID_COL, WHITE),
            "cavitand": ("s", TRAIN_COL, INK),
            "pillararene": ("D", WHITE, INK),
        }
        for xm_i, yp_i, fm_i, mod_i in zip(dg_true_81, dg_pred_bl_81, fam_81, is_mod_81):
            mk_f, col_f, ec_f = fam_mk_map.get(str(fm_i), ("o", MUTED, WHITE))
            px_i, py_i = x_sc(float(xm_i)), y_sc(float(yp_i))
            if not (sc_x0 <= px_i <= sc_x1 and sc_y0 <= py_i <= sc_y1):
                raise ValueError(f"Scatter point out of bounds: ({xm_i}, {yp_i})")
            ax.plot([px_i], [py_i], marker=mk_f, ms=2.7, mfc=col_f, mec=ec_f, mew=LW_THIN, ls="none", zorder=4)
            if bool(mod_i):
                ax.plot([px_i], [py_i], marker="o", ms=4.2, mfc="none", mec=INK, mew=LW_THIN, ls="none", zorder=5)

        rx0, rx1 = 142.2, 166.2
        ry0_in, ry1_in = 118.0, 147.0
        res_lo, res_hi = -3.0, 2.0

        def x_res(rv: float) -> float:
            return rx0 + (rv - res_lo) / (res_hi - res_lo) * (rx1 - rx0)

        T("c", 0.5 * (rx0 + rx1), 149.2, "Modified CDs (n = 21)", FS_SUB, INK, weight="bold", ha="center")
        ax.add_patch(Rectangle((x_res(-1.0), ry0_in), x_res(1.0) - x_res(-1.0), ry1_in - ry0_in, fc=ACCEPT_BG, ec="none", zorder=1))
        ax.plot([x_res(0.0), x_res(0.0)], [ry0_in, ry1_in], color=INK, lw=LW_THIN, ls=(0, (2.2, 1.4)), zorder=2)
        mod_rows = [
            ("Naive_50_50", "Blend", 142.5),
            ("AttentiveFP", "AFP", 135.2),
            ("PAIR_RF", "RF", 127.9),
            ("2D_PackingElecProxy_RF", "2D", 120.6),
        ]
        rng_jit = np.random.default_rng(20261211)
        for mk_r, short_r, y_mr in mod_rows:
            T("c", rx0 - 1.2, y_mr - 0.75, short_r, FS_SUB, INK, ha="right")
            ax.plot([rx0, rx1], [y_mr, y_mr], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            rv_arr = mod21_res[mk_r]
            col_r = MODEL_STYLE[mk_r][0]
            jit_y = rng_jit.uniform(-1.1, 1.1, size=len(rv_arr))
            for rv_i, dy_i in zip(rv_arr, jit_y):
                xr_i = x_res(float(np.clip(rv_i, res_lo + 0.08, res_hi - 0.08)))
                ax.plot([xr_i], [y_mr + float(dy_i)], marker="o", ms=2.1, mfc=col_r, mec="none", alpha=0.82, ls="none", zorder=4)
            xm_bar = x_res(float(np.mean(rv_arr)))
            ax.plot([xm_bar, xm_bar], [y_mr - 1.9, y_mr + 1.9], color=INK, lw=LW_BAR, zorder=5)
        ax.plot([rx0, rx1], [ry0_in, ry0_in], color=MUTED, lw=LW_THIN, zorder=3)
        for rtk in (-2, 0, 2):
            xrt = x_res(float(rtk))
            ax.plot([xrt, xrt], [ry0_in - 0.8, ry0_in], color=MUTED, lw=LW_THIN, zorder=3)
            tl_r = "0" if rtk == 0 else (f"+{rtk}" if rtk > 0 else f"−{abs(rtk)}")
            T("c", xrt, ry0_in - 3.0, tl_r, FS_SUB, MUTED, ha="center")
        T("c", 0.5 * (rx0 + rx1), ry0_in - 6.0, "ΔG° residual (kcal/mol)", FS_SUB, MUTED, ha="center")

        rows_c = [
            "PAIR_RF",
            "Naive_50_50",
            "FM2026_HostGuestFormula_RF",
            "2D_PackingElecProxy_RF",
            "MoLFormer_XL_Ridge",
            "3D_OpenPore_FullComp_RF",
            "AttentiveFP",
        ]
        row_ys_c = [104.4 - 3.05 * i for i in range(7)]
        for m_k, ry in zip(rows_c, row_ys_c):
            draw_style_glyph("c", m_k, 90.2, ry, ms=3.3, obs_r=0.48)
            short_nm = {
                "PAIR_RF": "Descriptor-RF",
                "Naive_50_50": "50/50 Blend",
                "FM2026_HostGuestFormula_RF": "Formula RF (+T,pH)",
                "2D_PackingElecProxy_RF": "2D packing proxy",
                "MoLFormer_XL_Ridge": "MoLFormer-XL",
                "3D_OpenPore_FullComp_RF": "3D open-pore RF",
                "AttentiveFP": "AttentiveFP",
            }[m_k]
            T("c", 92.1, ry - 0.75, short_nm, FS_SUB, INK)

        ext_cohorts = [
            ("C1", "ext_itc_pair_disjoint_all_81", "81 pair", 115.5, 123.5, 0.30, 0.66, [0.4, 0.6]),
            ("C2", "ext_itc_guest_and_pair_disjoint_44", "44 guest", 127.0, 139.2, 0.15, 0.62, [0.2, 0.5]),
            ("C3", "ext_itc_SAMPL7_9_unseen_modified_CDs_21", "21 mod. CD", 142.4, 166.4, -0.45, 0.40, [-0.3, 0.0, 0.3]),
        ]
        yb0_c, yb1_c = 84.4, 106.0
        off_scale_seen: set[tuple[str, str]] = set()
        panel_c_receipt = []
        ext_baselines_rec = {}
        for b_id, coh_k, h_lbl, px0, px1, r_lo, r_hi, l_ticks in ext_cohorts:
            sc_c = (px1 - px0) / (r_hi - r_lo)
            T("c", 0.5 * (px0 + px1), 106.8, h_lbl, FS_SUB, INK, ha="center")
            p3_coh_rf = p3_ext[(p3_ext["train_regime"] == "full_suprabench_2383") & (p3_ext["external_cohort"] == coh_k) & (p3_ext["model"] == "PAIR_RF")]
            bn_v = single_val(p3_coh_rf, "best_null_r2_mean", f"ext_bn:{coh_k}")
            bn_nm = str(p3_coh_rf["best_null_name"].iloc[0])
            ext_baselines_rec[coh_k] = {"name": bn_nm, "r2_mean": round(bn_v, 6)}
            x_bn = px0 + (bn_v - r_lo) * sc_c
            if x_bn > px0:
                ax.add_patch(Rectangle((px0, yb0_c), min(x_bn, px1) - px0, yb1_c - yb0_c, fc=FORBID_GRAY, ec="none", zorder=1))
            ax.plot([x_bn, x_bn], [yb0_c, yb1_c], color=C_NULL, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
            ax.plot([px0, px1], [yb0_c, yb0_c], color=MUTED, lw=LW_THIN, zorder=3)
            for tk in l_ticks:
                xt = px0 + (tk - r_lo) * sc_c
                ax.plot([xt, xt], [yb0_c - 0.8, yb0_c], color=MUTED, lw=LW_THIN, zorder=3)
                tl = "0.0" if abs(tk) < 1e-9 else f"{tk:.1f}".replace("-", "−")
                T("c", xt, yb0_c - 2.8, tl, FS_SUB, MUTED, ha="center")
            for m_k, ry in zip(rows_c, row_ys_c):
                mv, sd_v = get_ext_stat(coh_k, m_k)
                xm = px0 + (mv - r_lo) * sc_c
                if xm < px0 + 0.8:
                    off_scale_seen.add((b_id, m_k))
                    ax.plot([px0 + 8.2, px1], [ry, ry], color=GRID_GRAY, lw=LW_THIN, zorder=1)
                    ax.add_patch(
                        FancyArrowPatch(
                            (px0 + 2.4, ry),
                            (px0 + 0.2, ry),
                            arrowstyle="-|>",
                            mutation_scale=4.2,
                            lw=LW_MED,
                            color=INK,
                            shrinkA=0,
                            shrinkB=0,
                            zorder=5,
                        )
                    )
                    T("c", px0 + 2.7, ry - 0.75, fmt(mv, 2), FS_SUB, INK)
                else:
                    ax.plot([px0, px1], [ry, ry], color=GRID_GRAY, lw=LW_THIN, zorder=1)
                    xw0 = max(px0 + 0.1, px0 + (mv - sd_v - r_lo) * sc_c)
                    xw1 = min(px1 - 0.1, px0 + (mv + sd_v - r_lo) * sc_c)
                    if sd_v > 1e-6:
                        ax.plot([xw0, xw1], [ry, ry], color=MUTED, lw=LW_THIN, zorder=4)
                    draw_style_glyph("c", m_k, xm, ry, ms=3.7, z=5, obs_r=0.52)
                panel_c_receipt.append({"cohort": coh_k, "model": m_k, "r2_mean": round(mv, 6), "r2_sd": round(sd_v, 6)})
        T("c", 141.0, 78.2, "zero-shot external R²", FS_SUB, MUTED, ha="center")

        card("b", "Partially reopened macrocycle pores yield no unbound 3D accuracy gain")
        col_specs_b = [
            ("vac", "Vacuum 1-conf", 11.8),
            ("open20", "M ≤ 20 open-pore", 34.0),
            ("sdf", "Deposited SDF", 56.2),
        ]
        row_specs_b = [
            ("bcd", "β-CD", 38.6, 35.6),
            ("cb7", "CB[7]", 12.8, 9.8),
        ]
        for _, col_hdr, tx0 in col_specs_b:
            T("b", tx0 + 10.67, 61.5, col_hdr, FS_SUB, INK, weight="bold", ha="center")

        snapped_tile_boxes: list[tuple[str, str, int, int, float]] = []
        for slug, r_lbl, ty0_req, lbl_y in row_specs_b:
            T("b", 10.7, ty0_req + 10.6, r_lbl, FS_LABEL, INK, weight="bold", ha="right")
            for st_tag, _, tx0_req in col_specs_b:
                arr_rgba, d_val = tile_arrays[(slug, st_tag)]
                x_px0 = int(round(tx0_req * DPI / 25.4))
                y_px0 = int(round(ty0_req * DPI / 25.4))
                tx0_s = x_px0 * 25.4 / DPI
                ty0_s = y_px0 * 25.4 / DPI
                tw_s = 504.0 * 25.4 / DPI
                tx1_s, ty1_s = tx0_s + tw_s, ty0_s + tw_s
                ax.imshow(arr_rgba, extent=(tx0_s, tx1_s, ty0_s, ty1_s), interpolation="nearest", aspect="auto", zorder=3)
                ax.set_xlim(0.0, W)
                ax.set_ylim(0.0, H)
                snapped_tile_boxes.append((slug, st_tag, x_px0, y_px0, d_val))
                panel_obstacles["b"].append((f"tile:{slug}:{st_tag}", (tx0_s, ty0_s + 0.4, tx1_s, ty1_s - 0.4)))
                if d_val > 0.0:
                    rad_mm = 0.5 * d_val * mm_per_A
                    ax.add_patch(
                        Circle(
                            (0.5 * (tx0_s + tx1_s), 0.5 * (ty0_s + ty1_s)),
                            radius=rad_mm,
                            fc="none",
                            ec=C_3D,
                            lw=LW_MED,
                            zorder=4,
                        )
                    )
                T("b", 0.5 * (tx0_s + tx1_s), lbl_y, f"{d_val:.2f} Å", FS_SUB, INK, ha="center")

        sb_len = 5.0 * mm_per_A
        ax.plot([10.8, 10.8 + sb_len], [6.4, 6.4], color=INK, lw=LW_BAR, solid_capstyle="butt", zorder=4)
        T("b", 10.8 + sb_len + 1.2, 5.7, "5 Å", FS_SUB, INK)

        px0_b, px1_b = 89.2, 129.8
        py0_b, py1_b = 13.5, 57.5

        def x_pore(d_a: float) -> float:
            return px0_b + (d_a / 8.5) * (px1_b - px0_b)

        hosts_6 = [
            ("alpha-CD", "α-CD", 54.0),
            ("beta-CD", "β-CD", 46.8),
            ("gamma-CD", "γ-CD", 39.6),
            ("CB[6]", "CB[6]", 32.4),
            ("CB[7]", "CB[7]", 25.2),
            ("CB[8]", "CB[8]", 18.0),
        ]
        for dt in (0, 2, 4, 6, 8):
            xd = x_pore(float(dt))
            ax.plot([xd, xd], [py0_b, py1_b], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            ax.plot([xd, xd], [py0_b - 0.8, py0_b], color=MUTED, lw=LW_THIN, zorder=3)
            T("b", xd, py0_b - 3.2, f"{dt}", FS_SUB, MUTED, ha="center")
        ax.plot([px0_b, px1_b], [py0_b, py0_b], color=MUTED, lw=LW_THIN, zorder=3)
        T("b", 0.5 * (px0_b + px1_b), 5.7, "free pore diameter (Å)", FS_SUB, MUTED, ha="center")

        ax.plot([89.0], [62.3], marker="x", ms=3.4, mec=C_GINE, mew=LW_MED, ls="none", zorder=5)
        T("b", 90.4, 61.5, "vac", FS_SUB, MUTED)
        ax.plot([98.5], [62.3], marker="o", ms=3.0, mfc=INK, mec=WHITE, mew=LW_THIN, ls="none", zorder=5)
        T("b", 99.9, 61.5, "SDF", FS_SUB, MUTED)
        ax.plot([109.2, 111.4], [62.3, 62.3], color=MUTED, lw=LW_MED, zorder=4)
        ax.plot([109.2, 109.2], [61.5, 63.1], color=MUTED, lw=LW_MED, zorder=4)
        ax.plot([111.4, 111.4], [61.5, 63.1], color=MUTED, lw=LW_MED, zorder=4)
        T("b", 112.4, 61.5, "cryst.", FS_SUB, MUTED)
        draw_style_glyph("b", "3D_OpenPore_FullComp_RF", 121.2, 62.3, ms=3.4, z=5, obs_r=0.45)
        T("b", 122.6, 61.5, "M≤20", FS_SUB, MUTED)
        rng_sw = np.random.default_rng(20261212)
        pore_chart_receipt = []
        for h_code, h_lbl, hy in hosts_6:
            T("b", 86.8, hy - 0.75, h_lbl, FS_SUB, INK, ha="right")
            ax.plot([px0_b, px1_b], [hy, hy], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            sub_hc = hc_6[hc_6["host6"] == h_code]
            for _, rc_i in sub_hc.iterrows():
                dv_i = float(rc_i["d_free"])
                de_i = float(rc_i["dE"])
                dy_i = float(rng_sw.uniform(-1.35, 1.35))
                ax.plot([x_pore(dv_i)], [hy + dy_i], marker="o", ms=2.2, mfc=de_color(de_i), mec="none", alpha=0.90, ls="none", zorder=2)

            d_vac = single_val(p2_mac[(p2_mac["host"] == h_code) & (p2_mac["source"] == "SupraBench_ETKDGv3_replay")], "axis_free_diameter_A", f"vac:{h_code}")
            sub_op = h_rows_p4[h_rows_p4["host"] == h_code]
            op_ds = sorted(pd.to_numeric(sub_op["axis_free_diameter_A"], errors="coerce").dropna().astype(float).tolist())
            pub_lo = float(pd.to_numeric(sub_op["published_diameter_low_A"], errors="coerce").dropna().iloc[0])
            pub_hi = float(pd.to_numeric(sub_op["published_diameter_high_A"], errors="coerce").dropna().iloc[0])
            sub_dep = p2_mac[(p2_mac["host"] == h_code) & (p2_mac["source"].isin(["OpenFF_Taproom", "SAMPL7", "SAMPL6"]))]
            dep_ds = sorted(pd.to_numeric(sub_dep["axis_free_diameter_A"], errors="coerce").dropna().astype(float).tolist())

            x_pl, x_ph = x_pore(pub_lo), x_pore(pub_hi)
            if x_ph > x_pl + 1e-6:
                ax.plot([x_pl, x_ph], [hy, hy], color=MUTED, lw=LW_MED, zorder=3)
            for xp_c in ({x_pl, x_ph} if x_ph > x_pl + 1e-6 else {x_pl}):
                ax.plot([xp_c, xp_c], [hy - 1.1, hy + 1.1], color=MUTED, lw=LW_MED, zorder=3)
            for dd in dep_ds:
                ax.plot([x_pore(dd)], [hy], marker="o", ms=3.2, mfc=INK, mec=WHITE, mew=LW_THIN, ls="none", zorder=4)
            for od in op_ds:
                draw_style_glyph("b", "3D_OpenPore_FullComp_RF", x_pore(od), hy, ms=3.8, z=5, obs_r=0.50)
            ax.plot([x_pore(d_vac)], [hy], marker="x", ms=3.8, mec=C_GINE, mew=LW_MED, ls="none", zorder=6)
            pore_chart_receipt.append({"host": h_code, "n_confs": int(len(sub_hc)), "vacuum_A": round(d_vac, 4), "open20_A": [round(v, 4) for v in op_ds], "deposited_A": [round(v, 4) for v in dep_ds]})

        cb_x, cb_y0, cb_h = 132.0, 22.0, 26.0
        n_cb_steps = 32
        for si in range(n_cb_steps):
            y_s = cb_y0 + (si / n_cb_steps) * cb_h
            ax.add_patch(Rectangle((cb_x, y_s), 1.6, cb_h / n_cb_steps + 0.05, fc=de_color(30.0 * (si + 0.5) / n_cb_steps), ec="none", zorder=3))
        ax.add_patch(Rectangle((cb_x, cb_y0), 1.6, cb_h, fc="none", ec=MUTED, lw=LW_THIN, zorder=4))
        T("b", cb_x + 0.8, cb_y0 + cb_h + 1.4, "ΔE", FS_SUB, MUTED, ha="center")
        T("b", cb_x + 2.2, cb_y0 - 0.5, "0", FS_SUB, MUTED)
        T("b", cb_x + 2.2, cb_y0 + cb_h - 1.2, "≥30", FS_SUB, MUTED)

        ox0, ox1 = 146.5, 166.8
        oy0, oy1 = 13.5, 55.5
        dmae_lim = 0.28

        def y_dmae(dv: float) -> float:
            return 0.5 * (oy0 + oy1) + (dv / dmae_lim) * 0.5 * (oy1 - oy0)

        T("b", 0.5 * (ox0 + ox1), 61.5, "ΔMAE vs 2D", FS_SUB, INK, weight="bold", ha="center")
        ax.plot([148.8], [59.1], marker="h", ms=3.4, mfc=WHITE, mec=C_3D, mew=LW_MED, ls="none", zorder=5)
        T("b", 150.2, 58.3, "DC", FS_SUB, MUTED)
        ax.plot([158.0], [59.1], marker="h", ms=3.4, mfc=C_3D, mec=INK, mew=LW_THIN, ls="none", zorder=5)
        T("b", 159.4, 58.3, "ITC", FS_SUB, MUTED)
        ax.add_patch(Rectangle((ox0, y_dmae(-0.23)), ox1 - ox0, y_dmae(0.23) - y_dmae(-0.23), fc=ACCEPT_BG, ec="none", zorder=1))
        ax.plot([ox0, ox1], [y_dmae(0.0), y_dmae(0.0)], color=INK, lw=LW_THIN, ls=(0, (2.2, 1.4)), zorder=2)
        ax.plot([ox0, ox0], [oy0, oy1], color=MUTED, lw=LW_THIN, zorder=3)
        ax.plot([ox0, ox1], [oy0, oy0], color=MUTED, lw=LW_THIN, zorder=3)
        for dtk_m in (-0.2, 0.0, 0.2):
            ym_t = y_dmae(dtk_m)
            ax.plot([ox0 - 0.8, ox0], [ym_t, ym_t], color=MUTED, lw=LW_THIN, zorder=3)
            tl_m = "0" if abs(dtk_m) < 1e-9 else (f"+{dtk_m:.1f}" if dtk_m > 0 else f"−{abs(dtk_m):.1f}")
            T("b", ox0 - 1.2, ym_t - 0.75, tl_m, FS_SUB, MUTED, ha="right")
        T("b", ox0 + 0.8, y_dmae(0.18), "±0.23 rep. SD", FS_SUB, MUTED)

        cat_xs = [("vac", "Vac", 150.2), ("open20", "M≤20", 156.8), ("sdf", "SDF", 163.4)]
        dc_map = {"vac": dc_vac_dmae, "open20": dc_op_dmae}
        for st_k, c_lbl, cx_o in cat_xs:
            ax.plot([cx_o, cx_o], [oy0 - 0.8, oy0], color=MUTED, lw=LW_THIN, zorder=3)
            T("b", cx_o, oy0 - 3.2, c_lbl, FS_SUB, MUTED, ha="center")
            pt_e, lo_e, hi_e = ext_dmae_cis[st_k]
            dx_e = 0.75 if st_k in dc_map else 0.0
            ax.plot([cx_o + dx_e, cx_o + dx_e], [y_dmae(np.clip(lo_e, -dmae_lim, dmae_lim)), y_dmae(np.clip(hi_e, -dmae_lim, dmae_lim))], color=C_3D, lw=LW_MED, zorder=4)
            ax.plot([cx_o + dx_e], [y_dmae(pt_e)], marker="h", ms=3.8, mfc=C_3D, mec=INK, mew=LW_THIN, ls="none", zorder=5)
            if st_k in dc_map:
                pt_i, lo_i, hi_i = dc_map[st_k]
                ax.plot([cx_o - 0.75, cx_o - 0.75], [y_dmae(np.clip(lo_i, -dmae_lim, dmae_lim)), y_dmae(np.clip(hi_i, -dmae_lim, dmae_lim))], color=INK, lw=LW_MED, zorder=4)
                ax.plot([cx_o - 0.75], [y_dmae(pt_i)], marker="h", ms=3.8, mfc=WHITE, mec=C_3D, mew=LW_MED, ls="none", zorder=5)
        T("b", ox0 - 1.2, oy1 + 1.2, "kcal/mol", FS_SUB, MUTED, ha="right")

        fig.canvas.draw()
        g7_min_margin_obs = float("inf")
        for p_key, txts in panel_texts.items():
            cx0, cy0, cw, ch = CARDS[p_key]
            bboxes = [(t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())) for t in txts]
            for s_txt, bb in bboxes:
                if "$" in s_txt:
                    raise ValueError(f"Raw '$' leak in {p_key}: '{s_txt}'")
                m_obs = min(bb.x0 - cx0, (cx0 + cw) - bb.x1, bb.y0 - cy0, (cy0 + ch) - bb.y1)
                g7_min_margin_obs = min(g7_min_margin_obs, float(m_obs))
                if m_obs < 1.2:
                    raise ValueError(
                        f"G7 margin violation in panel {p_key} for '{s_txt}': "
                        f"bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f}) vs card=({cx0},{cy0},{cx0+cw},{cy0+ch})"
                    )
            for i_b in range(len(bboxes)):
                s1, b1 = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2, b2 = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in panel {p_key}: '{s1}' overlaps '{s2}'")
                for o_lbl, (ox0_o, oy0_o, ox1_o, oy1_o) in panel_obstacles[p_key]:
                    if b1.x0 < ox1_o - 0.05 and ox0_o < b1.x1 - 0.05 and b1.y0 < oy1_o - 0.05 and oy0_o < b1.y1 - 0.05:
                        raise ValueError(f"G7 text-obstacle overlap in panel {p_key}: '{s1}' overlaps '{o_lbl}'")

        panel_word_counts = {p_k: sum(len(t.get_text().split()) for t in txts) for p_k, txts in panel_texts.items()}
        total_words = sum(panel_word_counts.values())
        if total_words > 210:
            raise ValueError(f"Figure 4 word count {total_words} > 210 ({panel_word_counts})")

        save_fig(fig, "Figure_4", receipt)

        saved_png = np.asarray(Image.open(OUT_DIR / "Figure_4.png").convert("RGB"), dtype=np.int16)
        ch_png = int(saved_png.shape[0])
        yy_t, xx_t = np.ogrid[:504, :504]
        rad_grid = np.sqrt((xx_t - 251.5) ** 2 + (yy_t - 251.5) ** 2)
        for slug, st_tag, x_px0, y_px0, d_val in snapped_tile_boxes:
            r0_img = ch_png - (y_px0 + 504)
            r1_img = ch_png - y_px0
            crop_rgb = saved_png[r0_img:r1_img, x_px0 : x_px0 + 504]
            src_rgba = tile_arrays[(slug, st_tag)][0].astype(np.float64)
            alpha_f = src_rgba[:, :, 3:4] / 255.0
            exp_rgb = np.rint(src_rgba[:, :, :3] * alpha_f + 255.0 * (1.0 - alpha_f)).astype(np.int16)
            mask = (np.abs(rad_grid - 0.5 * d_val * (504.0 / field_used)) > 4.0) if d_val > 0.0 else np.ones((504, 504), dtype=bool)
            max_d = int(np.abs(crop_rgb[mask] - exp_rgb[mask]).max())
            if max_d > 1:
                raise ValueError(f"R4 1:1 pixel equality failed on fig5_{slug}_{st_tag}: max_rgb_diff={max_d}")

        for rdir in (FIG_ROOT / "assets_3d_cache" / "reviews", FIG_ROOT / "assets_3d_cache" / "reviews"):
            if rdir.exists():
                (rdir / "fig4_data_receipt.json").write_text(
                    json.dumps(
                        {
                            "canvas_mm": [W, H],
                            "total_words": total_words,
                            "panel_words": panel_word_counts,
                            "g7_min_margin_mm": round(g7_min_margin_obs, 4),
                            "pair_rf_stratum_maes_kcal": rf_stratum_maes_round,
                            "double_cold_open20_dmae_vs_2d": [round(x, 4) for x in dc_op_dmae],
                            "external_81_dmae_vs_2d": {k: [round(x, 4) for x in v] for k, v in ext_dmae_cis.items()},
                            "pore_chart": pore_chart_receipt,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )


def build_figure_5(receipt: dict) -> None:
    W, H = 172.0, 148.0
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 1.8, 6.6, 5.0
    FS_LETTER, FS_TITLE, FS_LABEL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_BAR, LW_OBS = 0.50, 0.75, 1.00, 1.25
    BW_B, BW_W = VALID_COL, TRAIN_LIGHT

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (2.5, 76.0, 108.5, 69.5),
        "b": (114.5, 76.0, 55.0, 69.5),
        "c": (2.5, 2.5, 126.5, 70.0),
        "d": (132.5, 2.5, 37.0, 70.0),
    }

    rc_fig5 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "lines.solid_capstyle": "butt",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    summ = pd.read_csv(BASE_RES / "revised_metrics_summary.csv")
    fsum = summ[summ["regime"] == "family_cold"].copy()
    pfam = pd.read_parquet(BASE_RES / "predictions_revised_family.parquet")
    p1_int = pd.read_csv(PROTO_RES / "foundation_models" / "fm_internal_summary.csv")
    p1_fam = pd.read_parquet(PROTO_RES / "foundation_models" / "fm_family_preds.parquet")
    p3_int = pd.read_csv(PROTO_RES / "conformal_and_calibration" / "blending_gating_internal_summary.csv")
    p3_fam = pd.read_parquet(PROTO_RES / "conformal_and_calibration" / "conformal_family_preds.parquet")
    p4_shap = pd.read_csv(PROTO_RES / "supramolecular_chemistry" / "c1_treeshap_kcal_by_family.csv", dtype=str)
    p4_med = pd.read_csv(PROTO_RES / "supramolecular_chemistry" / "c2_protonation_and_medium_strata.csv", dtype=str)
    hfa = pd.read_csv(CUR_DIR / "host_family_audit.tsv", sep="\t")
    clean_df = pd.read_csv(SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv")

    def one_float(df_sub: pd.DataFrame, col: str, ctx: str) -> float:
        if len(df_sub) != 1:
            raise ValueError(f"Expected 1 row for {ctx}, got {len(df_sub)}")
        return float(df_sub[col].iloc[0])

    best_ft = "ChemBERTa2_MTR_FT"
    h_to_rev = dict(zip(hfa["host_smiles"].astype(str), hfa["revised_family_label"].astype(str)))
    clean_df["rev_fam"] = clean_df["host_smiles"].astype(str).map(h_to_rev)
    cb_dg_all = -KCAL * clean_df.loc[clean_df["rev_fam"] == "cucurbituril", "y"].to_numpy(dtype=np.float64)
    cd_sub_rf = pfam[(pfam["family_display"] == "cyclodextrin") & (pfam["model"] == "PAIR_RF")]
    cd_sub_afp = pfam[(pfam["family_display"] == "cyclodextrin") & (pfam["model"] == "AttentiveFP")]
    cd_dg_meas = -KCAL * cd_sub_rf.groupby("row_index")["y_true"].first().sort_index().to_numpy(dtype=np.float64)
    cd_dg_rf = -KCAL * cd_sub_rf.groupby("row_index")["y_pred"].mean().sort_index().to_numpy(dtype=np.float64)
    cd_dg_afp = -KCAL * cd_sub_afp.groupby("row_index")["y_pred"].mean().sort_index().to_numpy(dtype=np.float64)
    if len(cb_dg_all) != 733 or len(cd_dg_meas) != 352:
        raise ValueError("Ridge sample count mismatch")

    fam_specs = [
        ("cyclodextrin", "Cyclodextrin"),
        ("cucurbituril", "Cucurbituril"),
        ("calixarene", "Calixarene"),
        ("miscellaneous_hosts", "Misc. hosts"),
    ]
    focus_models = ["PAIR_RF", "Naive_50_50", "AttentiveFP", best_ft, "guest_only_RF"]
    h_smi_map = clean_df["host_smiles"].to_dict()

    def compute_bw_one(df_p: pd.DataFrame, m_name: str) -> tuple[float, float, float]:
        sub = df_p[(df_p["family_display"] == "cyclodextrin") & (df_p["model"] == m_name)].copy()
        sub["host_smi"] = sub["row_index"].map(h_smi_map)
        bms, wms, rhos = [], [], []
        for s_idx in range(5):
            g = sub[sub["seed"] == s_idx].sort_values("row_index").copy()
            ry = stats.rankdata(g["y_true"].to_numpy()) - 0.5 * (len(g) + 1)
            rp = stats.rankdata(g["y_pred"].to_numpy()) - 0.5 * (len(g) + 1)
            den = float(np.sqrt(np.sum(ry ** 2) * np.sum(rp ** 2)))
            g["ry"], g["rp"] = ry, rp
            bm = sum(len(hg) * float(hg["ry"].mean()) * float(hg["rp"].mean()) for _, hg in g.groupby("host_smi")) / den
            wm = sum(float(np.sum((hg["ry"].to_numpy() - hg["ry"].mean()) * (hg["rp"].to_numpy() - hg["rp"].mean()))) for _, hg in g.groupby("host_smi")) / den
            bms.append(bm)
            wms.append(wm)
            rhos.append(float(stats.spearmanr(g["y_true"].to_numpy(), g["y_pred"].to_numpy()).statistic))
        return float(np.mean(bms)), float(np.mean(wms)), float(np.mean(rhos))

    bw_all: dict[str, tuple[float, float, float]] = {}
    for m_k in focus_models:
        src_df = p3_fam if m_k == "Naive_50_50" else (p1_fam if m_k == best_ft else pfam)
        bw_all[m_k] = compute_bw_one(src_df, m_k)

    fam_metrics: dict[tuple[str, str], dict[str, float]] = {}
    for f_unit, _ in fam_specs:
        for m_k in focus_models:
            if m_k == "Naive_50_50":
                sub_m = p3_int[(p3_int["regime"] == "family_cold") & (p3_int["unit"] == f_unit) & (p3_int["model"] == m_k)]
                r2m = one_float(sub_m, "r2_mean", f"p3:{f_unit}:{m_k}")
                biask = KCAL * one_float(sub_m, "signed_offset_mean", f"p3_off:{f_unit}:{m_k}")
            elif m_k == best_ft:
                sub_m = p1_int[(p1_int["regime"] == "family_cold") & (p1_int["unit"] == f_unit) & (p1_int["model"] == m_k)]
                r2m = one_float(sub_m, "r2_mean", f"p1:{f_unit}:{m_k}")
                biask = KCAL * one_float(sub_m, "offset_mean", f"p1_off:{f_unit}:{m_k}")
            else:
                sub_m = fsum[(fsum["unit"] == f_unit) & (fsum["model"] == m_k)]
                r2m = one_float(sub_m, "r2_mean", f"fsum:{f_unit}:{m_k}")
                biask = KCAL * one_float(sub_m, "offset_mean", f"fsum_off:{f_unit}:{m_k}")
            fam_metrics[(f_unit, m_k)] = {"r2": r2m, "bias_kcal": biask}

    M_p4 = p4_shap[p4_shap["seed"] == "five_seed_mean"].copy()
    HO_REG, FF_REG = "suprabench_no_cyclodextrin_2031", "full_suprabench_2383"
    raw_donors: dict[str, dict[str, dict[str, float]]] = {}
    for sc_k in ("internal_family_cold", "external_ITC"):
        d_sub = M_p4[
            (M_p4["record_type"] == "in_bag_donor")
            & (M_p4["family"] == "cyclodextrin")
            & (M_p4["train_regime"] == HO_REG)
            & (M_p4["scope"] == sc_k)
        ]
        raw_donors[sc_k] = {}
        for _, r_d in d_sub.iterrows():
            dt = str(r_d["term"])
            if dt == "cyclodextrin":
                continue
            raw_donors[sc_k][dt] = {
                "share_pct": 100.0 * float(r_d["train_row_fraction"]),
                "leaf_pct": 100.0 * float(r_d["leaf_weight_fraction"]),
                "offset_kcal": float(r_d["bias_pred_minus_obs_kcal_mol"]),
            }

    ribbon_groups = [
        ("cucurbituril", "Cucurbituril", C_DESC, "#9BBCE3"),
        ("calixarene", "Calixarene", "#6B7C93", "#CBD4E1"),
        ("other_merged", "Other 5 families", "#AEBBD0", "#E3E8F0"),
    ]
    tot_off_sb = sum(v["offset_kcal"] for v in raw_donors["internal_family_cold"].values())
    tot_off_itc = sum(v["offset_kcal"] for v in raw_donors["external_ITC"].values())
    if abs(tot_off_sb - (-3.3569)) > 0.002 or abs(tot_off_itc - (-3.5929)) > 0.002:
        raise ValueError(f"Donor offset totals drifted: {tot_off_sb}, {tot_off_itc}")

    def agg_donor(sc_k: str, gk: str) -> tuple[float, float, float, float]:
        dmap = raw_donors[sc_k]
        tot_neg = sum(abs(min(0.0, v["offset_kcal"])) for v in dmap.values())
        keys = [gk] if gk in ("cucurbituril", "calixarene") else ["other", "pillararene", "cavitand", "cyclophane", "crown_ether"]
        sh = sum(dmap[k]["share_pct"] for k in keys)
        lw = sum(dmap[k]["leaf_pct"] for k in keys)
        off = sum(dmap[k]["offset_kcal"] for k in keys)
        b_pct = 100.0 * sum(abs(min(0.0, dmap[k]["offset_kcal"])) for k in keys) / tot_neg
        return sh, lw, b_pct, off

    shap_col_keys = [
        ("Aromatic_Pi_and_Conformational_Flexibility", "Ring"),
        ("Hydrogen_Bonding_and_Polar_Surface", "H-bond"),
        ("Hydrophobic_Desolvation_and_Cavity_Packing_Size", "Size"),
        ("Electrostatic_Charge_and_Portal_IonDipole", "Charge"),
    ]
    wf_specs = [
        ("ho_sb", "Held-out CD (SupraBench)", "internal_family_cold", HO_REG, True),
        ("ho_itc", "Held-out CD (ext. ITC)", "external_ITC", HO_REG, True),
        ("seen_cd", "Seen CD (in training)", "internal_full_fit", FF_REG, False),
    ]
    wf_rows = []
    for rk, rlbl, sc_s, tr_s, is_ho in wf_specs:
        b_sub = M_p4[
            (M_p4["record_type"] == "baseline")
            & (M_p4["term"] == "forest_expected_value")
            & (M_p4["scope"] == sc_s)
            & (M_p4["train_regime"] == tr_s)
            & (M_p4["family"] == "cyclodextrin")
        ]
        pri = one_float(b_sub, "expected_value_kcal_mol", f"wf_pri:{rk}")
        prd = one_float(b_sub, "predicted_mean_kcal_mol", f"wf_prd:{rk}")
        obs = one_float(b_sub, "observed_mean_kcal_mol", f"wf_obs:{rk}")
        g_sub = M_p4[(M_p4["record_type"] == "physical_group") & (M_p4["scope"] == sc_s) & (M_p4["train_regime"] == tr_s) & (M_p4["family"] == "cyclodextrin")]
        steps = [(short_c, one_float(g_sub[g_sub["term"] == full_c], "signed_mean_shap_kcal_mol", f"wf:{rk}:{full_c}")) for full_c, short_c in shap_col_keys]
        if abs((pri + sum(v for _, v in steps)) - prd) > 1e-4:
            raise ValueError(f"TreeSHAP additivity failed on {rk}")
        wf_rows.append({"key": rk, "label": rlbl, "held_out": is_ho, "prior": pri, "pred": prd, "obs": obs, "steps": steps})

    med_oof = p4_med[
        (p4_med["record_type"] == "stratified_oof")
        & (p4_med["scope"] == "internal")
        & (p4_med["regime"] == "double_cold")
    ].copy()
    med_specs = [
        ("buffer", "Buffered water"),
        ("water", "Recorded water"),
        ("outside_water_buffer", "Outside water"),
        ("aqueous_23_to_27_C", "Aqueous 23–27 °C"),
    ]
    med_models = ["Naive_50_50", "PAIR_RF", "AttentiveFP"]
    med_data: dict[str, dict] = {}
    for st_k, st_lbl in med_specs:
        sm = med_oof[med_oof["stratum"] == st_k]
        r_ctrl = sm[sm["model"] == "best_tuned_null_heldout_envelope"]
        n_ev = int(round(one_float(r_ctrl, "n_eval", f"med_n:{st_k}")))
        ctrl_r2 = one_float(r_ctrl, "r2", f"med_ctrl:{st_k}")
        m_vals = {mk: one_float(sm[sm["model"] == mk], "r2", f"med:{st_k}:{mk}") for mk in med_models}
        med_data[st_k] = {"label": st_lbl, "n_eval": n_ev, "control_r2": ctrl_r2, "models": m_vals}

    ren_rec1 = json.loads((FIG1_RENDER_DIR / "render_receipt.json").read_text(encoding="utf-8"))
    rec1_map = {it["name"]: it for it in ren_rec1["items"]}

    with plt.rc_context(rc_fig5):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def style_key_for(m_k: str) -> str:
            return "NULL_SHORTCUT" if m_k == "guest_only_RF" else m_k

        def draw_style_glyph(panel: str, m_k: str, gx: float, gy: float, ms: float, z: int = 5, obs_r: float = 0.55) -> None:
            sk = style_key_for(m_k)
            m_col, m_mk, m_filled, _ = MODEL_STYLE[sk]
            ax.plot([gx], [gy], marker=m_mk, ms=ms, mfc=m_col if m_filled else WHITE, mec=INK if m_filled else m_col, mew=LW_THIN, ls="none", zorder=z)
            if obs_r > 0:
                panel_obstacles[panel].append((f"glyph:{m_k}:{gx:.1f}:{gy:.1f}", (gx - obs_r, gy - obs_r, gx + obs_r, gy + obs_r)))

        card("a", "Held-out cyclodextrins predicted at cucurbituril ΔG°")
        dg_x0_a, dg_x1_a = 30.0, 93.0
        dg_min_a, dg_max_a = -13.5, 0.5

        def x_dga(v: float | np.ndarray) -> float | np.ndarray:
            return dg_x0_a + (np.asarray(v) - dg_min_a) / (dg_max_a - dg_min_a) * (dg_x1_a - dg_x0_a)

        grid_dg = np.linspace(dg_min_a, dg_max_a, 240)
        ridges = [
            ("Training CBs (733)", cb_dg_all, 127.0, TRAIN_LIGHT, VALID_COL),
            ("Measured CDs (352)", cd_dg_meas, 115.0, "#D8E2EE", INK),
            ("AttentiveFP", cd_dg_afp, 103.0, "#F7DFBE", C_AFP),
            ("Descriptor-RF", cd_dg_rf, 91.0, "#C9DCF2", C_DESC),
        ]
        for r_lbl, arr_r, y_base, fc_r, ec_r in ridges:
            T("a", 28.5, y_base + 1.0, r_lbl, FS_SUB, INK, ha="right")
            ax.plot([dg_x0_a, dg_x1_a], [y_base, y_base], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            kde = stats.gaussian_kde(arr_r)
            dens = kde(grid_dg)
            mask_rng = (grid_dg >= max(dg_min_a, float(arr_r.min()) - 0.25)) & (grid_dg <= min(dg_max_a, float(arr_r.max()) + 0.25))
            gx_sub = grid_dg[mask_rng]
            dy_sub = dens[mask_rng] / float(dens.max()) * 8.2
            px_sub = [float(x_dga(v)) for v in gx_sub]
            py_sub = [y_base + float(dv) for dv in dy_sub]
            poly_r = [(px_sub[0], y_base)] + list(zip(px_sub, py_sub)) + [(px_sub[-1], y_base)]
            ax.add_patch(Polygon(poly_r, closed=True, fc=fc_r, ec="none", zorder=2))
            ax.plot(px_sub, py_sub, color=ec_r, lw=LW_MED, zorder=3)
            xm_r = float(x_dga(float(arr_r.mean())))
            ax.plot([xm_r, xm_r], [y_base, y_base + 5.2], color=ec_r, lw=LW_BAR, zorder=4)

        ax.add_patch(
            FancyArrowPatch(
                (dg_x0_a + 2.5, 133.0),
                (dg_x0_a + 0.2, 133.0),
                arrowstyle="-|>",
                mutation_scale=4.0,
                lw=LW_MED,
                color=MUTED,
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
        )
        T("a", dg_x0_a + 2.9, 132.3, f"min {cb_dg_all.min():.1f}".replace("-", "−"), FS_SUB, MUTED)

        xcb_m = float(x_dga(float(cb_dg_all.mean())))
        xcd_m = float(x_dga(float(cd_dg_meas.mean())))
        xrf_m = float(x_dga(float(cd_dg_rf.mean())))
        xafp_m = float(x_dga(float(cd_dg_afp.mean())))
        ax.plot([xcb_m, xcb_m], [89.2, 136.0], color=MUTED, lw=LW_THIN, ls=(0, (2.4, 1.6)), zorder=2)
        ax.plot([xcd_m, xcd_m], [89.2, 124.0], color=INK, lw=LW_THIN, ls=(0, (2.4, 1.6)), zorder=2)
        T("a", xcb_m, 136.8, "−7.01", FS_SUB, MUTED, ha="center")
        T("a", xcd_m, 124.8, "−3.71", FS_SUB, INK, ha="center")

        ax.add_patch(FancyArrowPatch((xcd_m, 101.2), (xafp_m, 101.2), arrowstyle="-|>", mutation_scale=4.2, lw=LW_MED, color=C_AFP, shrinkA=0, shrinkB=0, zorder=5))
        T("a", xcd_m + 1.2, 100.5, "−0.29", FS_SUB, AFP_TEXT)

        ax.add_patch(FancyArrowPatch((xcd_m, 89.2), (xrf_m, 89.2), arrowstyle="-|>", mutation_scale=5.0, lw=LW_OBS, color=C_DESC, shrinkA=0, shrinkB=0, zorder=5))
        T("a", 0.5 * (xcd_m + xrf_m), 86.2, "−3.36 kcal/mol", FS_SUB, C_DESC, weight="bold", ha="center")

        ax.plot([dg_x0_a, dg_x1_a], [85.2, 85.2], color=MUTED, lw=LW_THIN, zorder=3)
        for dtk in (-12, -9, -6, -3, 0):
            xdt = float(x_dga(float(dtk)))
            ax.plot([xdt, xdt], [84.4, 85.2], color=MUTED, lw=LW_THIN, zorder=3)
            tl_a = "0" if dtk == 0 else f"−{abs(dtk)}"
            T("a", xdt, 81.8, tl_a, FS_SUB, MUTED, ha="center")
        T("a", 0.5 * (dg_x0_a + dg_x1_a), 78.2, "binding free energy ΔG° (kcal/mol, 298.15 K)", FS_SUB, MUTED, ha="center")

        for r_nm, y0_req, h_tag, y_tag in [
            ("fam_cucurbituril", 124.6, "CB[8]", 125.0),
            ("fam_cyclodextrin", 101.5, "β-CD", 99.2),
        ]:
            it1 = rec1_map[r_nm]
            p1 = FIG1_RENDER_DIR / it1["png"]
            if hashlib.sha256(p1.read_bytes()).hexdigest() != it1["png_sha256"]:
                raise ValueError(f"SHA mismatch on {p1}")
            arr1 = np.asarray(Image.open(p1).convert("RGBA"))
            x0_s = round(95.6 * DPI / 25.4) * 25.4 / DPI
            y0_s = round(y0_req * DPI / 25.4) * 25.4 / DPI
            wm1 = arr1.shape[1] * 25.4 / DPI
            hm1 = arr1.shape[0] * 25.4 / DPI
            ax.imshow(arr1, extent=(x0_s, x0_s + wm1, y0_s, y0_s + hm1), interpolation="nearest", aspect="auto", zorder=3)
            ax.set_xlim(0.0, W)
            ax.set_ylim(0.0, H)
            ys_a1, xs_a1 = np.where(arr1[:, :, 3] > 15)
            ox0_t = x0_s + float(xs_a1.min()) * 25.4 / DPI
            ox1_t = x0_s + float(xs_a1.max() + 1) * 25.4 / DPI
            oy0_t = y0_s + float(arr1.shape[0] - 1 - ys_a1.max()) * 25.4 / DPI
            oy1_t = y0_s + float(arr1.shape[0] - ys_a1.min()) * 25.4 / DPI
            panel_obstacles["a"].append((f"3d:{r_nm}", (ox0_t, oy0_t + 0.15, ox1_t, oy1_t - 0.15)))
            T("a", x0_s + 0.5 * wm1, y_tag, h_tag, FS_SUB, MUTED, ha="center")

        card("b", "Family bias and CD ρ")
        bx0_b, bx1_b = 135.5, 167.0
        b_min_v, b_max_v = -4.2, 2.3

        def x_bias(bv: float) -> float:
            return bx0_b + (bv - b_min_v) / (b_max_v - b_min_v) * (bx1_b - bx0_b)

        ax.plot([x_bias(0.0), x_bias(0.0)], [109.0, 136.5], color=INK, lw=LW_THIN, ls=(0, (2.2, 1.4)), zorder=2)
        fam_ys_b = [133.5, 126.5, 119.5, 112.5]
        for (f_unit, f_disp), fy in zip(fam_specs, fam_ys_b):
            T("b", 134.2, fy - 0.75, f_disp, FS_SUB, INK, ha="right")
            ax.plot([bx0_b, bx1_b], [fy, fy], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            x_rf_b = x_bias(fam_metrics[(f_unit, "PAIR_RF")]["bias_kcal"])
            x_af_b = x_bias(fam_metrics[(f_unit, "AttentiveFP")]["bias_kcal"])
            ax.plot([x_rf_b, x_af_b], [fy, fy], color=INK, lw=LW_BAR, zorder=3)
            for m_k in focus_models:
                xb_m = x_bias(fam_metrics[(f_unit, m_k)]["bias_kcal"])
                draw_style_glyph("b", m_k, xb_m, fy, ms=3.5, z=6 if m_k == "PAIR_RF" else 5, obs_r=0.48)
        ax.plot([bx0_b, bx1_b], [109.0, 109.0], color=MUTED, lw=LW_THIN, zorder=3)
        for btk in (-4, -2, 0, 2):
            xbt = x_bias(float(btk))
            ax.plot([xbt, xbt], [108.2, 109.0], color=MUTED, lw=LW_THIN, zorder=3)
            tl_b = "0" if btk == 0 else (f"+{btk}" if btk > 0 else f"−{abs(btk)}")
            T("b", xbt, 105.6, tl_b, FS_SUB, MUTED, ha="center")
        T("b", 0.5 * (bx0_b + bx1_b), 102.4, "signed ΔG° bias (kcal/mol)", FS_SUB, MUTED, ha="center")

        T("b", 116.3, 98.2, "CD Spearman ρ = B + W", FS_SUB, INK, weight="bold")
        ax.add_patch(Rectangle((149.0, 98.1), 2.1, 1.5, fc=BW_B, ec="none", zorder=2))
        T("b", 151.6, 98.2, "B", FS_SUB, MUTED)
        ax.add_patch(Rectangle((156.2, 98.1), 2.1, 1.5, fc=BW_W, ec="none", zorder=2))
        T("b", 158.8, 98.2, "W", FS_SUB, MUTED)

        rx0_b = 141.0
        r_scale = 36.0
        short_b_lbl = {
            "PAIR_RF": "Descriptor-RF",
            "Naive_50_50": "50/50 Blend",
            "AttentiveFP": "AttentiveFP",
            best_ft: "ChemBERTa-2 (FT)",
            "guest_only_RF": "Guest-only RF",
        }
        rho_ys = [94.2 - 3.3 * i for i in range(5)]
        for m_k, ry_r in zip(focus_models, rho_ys):
            draw_style_glyph("b", m_k, 117.5, ry_r, ms=3.2, obs_r=0.45)
            T("b", 119.3, ry_r - 0.75, short_b_lbl[m_k], FS_SUB, INK)
            bv, wv, rv = bw_all[m_k]
            wb_mm = bv * r_scale
            ww_mm = wv * r_scale
            ax.add_patch(Rectangle((rx0_b, ry_r - 1.0), wb_mm, 2.0, fc=BW_B, ec="none", zorder=3))
            ax.add_patch(Rectangle((rx0_b + wb_mm, ry_r - 1.0), ww_mm, 2.0, fc=BW_W, ec="none", zorder=3))
            T("b", rx0_b + wb_mm + ww_mm + 0.9, ry_r - 0.75, f"{rv:.2f}", FS_SUB, INK)

        card("c", "Donor-leaf routing and TreeSHAP ΔG° waterfalls")
        st_xs = [(17.0, 20.2, "Train"), (36.5, 39.7, "CD leaf"), (56.0, 59.2, "Bias")]
        st_y0, st_h = 15.0, 42.0
        for sx0_s, sx1_s, shdr in st_xs:
            T("c", 0.5 * (sx0_s + sx1_s), 59.0, shdr, FS_SUB, INK, weight="bold", ha="center")

        vals_sb = [agg_donor("internal_family_cold", gk) for gk, *_ in ribbon_groups]
        vals_itc = [agg_donor("external_ITC", gk) for gk, *_ in ribbon_groups]
        cols_pct = [
            [v[0] for v in vals_sb],
            [v[1] for v in vals_sb],
            [v[2] for v in vals_sb],
        ]
        seg_bounds: list[list[tuple[float, float]]] = []
        for ci, (sx0_s, sx1_s, _) in enumerate(st_xs):
            cur_top = st_y0 + st_h
            col_b = []
            for gi, (_, _, fc_g, _) in enumerate(ribbon_groups):
                h_seg = st_h * (cols_pct[ci][gi] / 100.0)
                y_bot = cur_top - h_seg
                ax.add_patch(Rectangle((sx0_s, y_bot), sx1_s - sx0_s, max(h_seg - 0.25, 0.2), fc=fc_g, ec="none", zorder=4))
                col_b.append((y_bot, cur_top))
                cur_top = y_bot
            seg_bounds.append(col_b)

        t_bez = np.linspace(0.0, 1.0, 36)
        w_bez = 3.0 * (t_bez ** 2) - 2.0 * (t_bez ** 3)
        for ci in range(2):
            x_l = st_xs[ci][1]
            x_r = st_xs[ci + 1][0]
            xs_rib = x_l + (x_r - x_l) * t_bez
            for gi, (_, _, _, rib_fc) in enumerate(ribbon_groups):
                yb_l, yt_l = seg_bounds[ci][gi]
                yb_r, yt_r = seg_bounds[ci + 1][gi]
                yt_curve = (1.0 - w_bez) * yt_l + w_bez * yt_r
                yb_curve = (1.0 - w_bez) * yb_l + w_bez * yb_r
                pts_rib = list(zip(xs_rib, yt_curve)) + list(zip(reversed(xs_rib), reversed(yb_curve)))
                ax.add_patch(Polygon(pts_rib, closed=True, fc=rib_fc, ec="none", alpha=0.65, zorder=2))

        T("c", 15.8, 0.5 * sum(seg_bounds[0][0]) - 0.75, "CB 36.1%", FS_SUB, C_DESC, weight="bold", ha="right")
        T("c", 15.8, 0.5 * sum(seg_bounds[0][1]) - 0.75, "Calix", FS_SUB, MUTED, ha="right")
        T("c", 15.8, 0.5 * sum(seg_bounds[0][2]) - 0.75, "Other", FS_SUB, MUTED, ha="right")
        T("c", 40.7, 0.5 * sum(seg_bounds[1][0]) + 0.8, "59.4%", FS_SUB, INK, weight="bold")
        T("c", 40.7, 0.5 * sum(seg_bounds[1][0]) - 2.2, "(56.7% ITC)", FS_SUB, INK)
        T("c", 60.2, 0.5 * sum(seg_bounds[2][0]) + 0.6, "−2.66", FS_SUB, C_DESC, weight="bold")
        T("c", 60.2, 0.5 * sum(seg_bounds[2][0]) - 2.4, "of −3.36", FS_SUB, INK)
        T("c", 38.1, 6.4, "SupraBench CD donor flow (ext. ITC −2.86 of −3.59)", FS_SUB, MUTED, ha="center")

        wx0, wx1 = 75.5, 125.5
        w_min, w_max = -7.6, -3.2

        def x_wf(gv: float) -> float:
            return wx0 + (gv - w_min) / (w_max - w_min) * (wx1 - wx0)

        for wtk in (-7, -6, -5, -4):
            xwt = x_wf(float(wtk))
            ax.plot([xwt, xwt], [15.0, 57.0], color=GRID_GRAY, lw=LW_THIN, zorder=1)

        wf_ys = [51.0, 37.5, 24.0]
        for w_row, wy in zip(wf_rows, wf_ys):
            T("c", wx0, wy + 4.3, w_row["label"], FS_SUB, INK, weight="bold")
            cur_g = w_row["prior"]
            ax.plot([x_wf(cur_g), x_wf(cur_g)], [wy - 2.6, wy + 2.6], color=MUTED, lw=LW_MED, zorder=4)
            for si_w, (s_nm, s_val) in enumerate(w_row["steps"]):
                nxt_g = cur_g + s_val
                yc_s = wy + 1.65 - 1.1 * si_w
                xl_s, xr_s = min(x_wf(cur_g), x_wf(nxt_g)), max(x_wf(cur_g), x_wf(nxt_g))
                small_step = abs(s_val) < 0.18
                ax.add_patch(
                    Rectangle(
                        (xl_s, yc_s - 0.48),
                        max(xr_s - xl_s, 0.35),
                        0.96,
                        fc=RULE_COL if small_step else div_color_editorial(s_val, clamp=1.0),
                        ec="none" if small_step else INK,
                        lw=0.0 if small_step else LW_THIN,
                        zorder=4,
                    )
                )
                cur_g = nxt_g
            xp_pr = x_wf(w_row["pred"])
            xp_ob = x_wf(w_row["obs"])
            draw_style_glyph("c", "PAIR_RF", xp_pr, wy, ms=3.8, z=5, obs_r=0.52)
            ax.plot([xp_ob, xp_ob], [wy - 2.6, wy + 2.6], color=INK, lw=LW_OBS, zorder=5)
            if w_row["held_out"]:
                ax.plot([xp_pr, xp_ob], [wy - 3.3, wy - 3.3], color=C_DESC, lw=LW_THIN, zorder=3)
                T("c", 0.5 * (xp_pr + xp_ob), wy - 6.0, f"{w_row['pred'] - w_row['obs']:.2f}".replace("-", "−"), FS_SUB, C_DESC, weight="bold", ha="center")
            else:
                T("c", 0.5 * (x_wf(w_row["prior"]) + xp_ob), wy - 5.6, "+1.65 flip", FS_SUB, C_DESC, weight="bold", ha="center")

        T("c", wx1, 59.0, "steps: Ring, H-bond, Size, Charge", FS_SUB, MUTED, ha="right")
        ax.plot([wx0, wx1], [15.0, 15.0], color=MUTED, lw=LW_THIN, zorder=3)
        for wtk in (-7, -6, -5, -4):
            xwt = x_wf(float(wtk))
            ax.plot([xwt, xwt], [14.2, 15.0], color=MUTED, lw=LW_THIN, zorder=3)
            T("c", xwt, 11.6, f"−{abs(wtk)}", FS_SUB, MUTED, ha="center")
        T("c", 0.5 * (wx0 + wx1), 6.4, "TreeSHAP ΔG° trajectory (kcal/mol; bar: obs.)", FS_SUB, MUTED, ha="center")

        card("d", "Medium strata")
        mx0, mx1 = 135.0, 167.2

        def x_med(rv: float) -> float:
            return mx0 + (rv - (-0.45)) / (0.52 - (-0.45)) * (mx1 - mx0)

        med_ys = [55.5, 43.5, 31.5, 18.5]
        ax.plot([mx0, mx1], [25.0, 25.0], color=RULE_COL, lw=LW_THIN, zorder=2)
        for (st_k, _), hy_m in zip(med_specs, med_ys):
            md = med_data[st_k]
            T("d", mx0, hy_m + 3.0, md["label"], FS_SUB, INK)
            T("d", mx1, hy_m + 3.0, f"{md['n_eval']}", FS_SUB, MUTED, ha="right")
            xc_c = x_med(md["control_r2"])
            ax.add_patch(Rectangle((mx0, hy_m - 2.6), max(xc_c - mx0, 0.0), 4.6, fc=FORBID_GRAY, ec="none", zorder=1))
            ax.plot([xc_c, xc_c], [hy_m - 2.6, hy_m + 2.0], color=C_NULL, lw=LW_MED, ls=(0, (3.0, 1.8)), zorder=3)
            for mi_d, mk_d in enumerate(med_models):
                ry_d = hy_m + 1.0 - 1.5 * mi_d
                ax.plot([mx0, mx1], [ry_d, ry_d], color=GRID_GRAY, lw=LW_THIN, zorder=1)
                draw_style_glyph("d", mk_d, x_med(md["models"][mk_d]), ry_d, ms=3.5, z=5, obs_r=0.48)

        ax.plot([mx0, mx1], [13.5, 13.5], color=MUTED, lw=LW_THIN, zorder=3)
        for mtk in (-0.4, 0.0, 0.4):
            xmt = x_med(mtk)
            ax.plot([xmt, xmt], [12.7, 13.5], color=MUTED, lw=LW_THIN, zorder=3)
            tl_m = "0" if abs(mtk) < 1e-9 else f"{mtk:.1f}".replace("-", "−")
            T("d", xmt, 10.1, tl_m, FS_SUB, MUTED, ha="center")
        T("d", 0.5 * (mx0 + mx1), 6.4, "double-cold R²", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        g7_min_margin = float("inf")
        for p_key, txts in panel_texts.items():
            cx0, cy0, cw, ch = CARDS[p_key]
            bboxes = [(t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())) for t in txts]
            for s_txt, bb in bboxes:
                if "$" in s_txt:
                    raise ValueError(f"Raw '$' leak in panel {p_key}: '{s_txt}'")
                m_obs = min(bb.x0 - cx0, (cx0 + cw) - bb.x1, bb.y0 - cy0, (cy0 + ch) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.2:
                    raise ValueError(
                        f"G7 margin violation in panel {p_key} for '{s_txt}': "
                        f"bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f}) vs card=({cx0},{cy0},{cx0+cw},{cy0+ch})"
                    )
            for i_b in range(len(bboxes)):
                s1, b1 = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2, b2 = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in panel {p_key}: '{s1}' overlaps '{s2}'")
                for o_lbl, (ox0_o, oy0_o, ox1_o, oy1_o) in panel_obstacles[p_key]:
                    if b1.x0 < ox1_o - 0.05 and ox0_o < b1.x1 - 0.05 and b1.y0 < oy1_o - 0.05 and oy0_o < b1.y1 - 0.05:
                        raise ValueError(f"G7 text-obstacle overlap in panel {p_key}: '{s1}' overlaps '{o_lbl}'")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 210:
            raise ValueError(f"Figure 5 word count {total_words} > 210 ({panel_words})")

        save_fig(fig, "Figure_5", receipt)

        for rdir in (FIG_ROOT / "assets_3d_cache" / "reviews", FIG_ROOT / "assets_3d_cache" / "reviews"):
            if rdir.exists():
                (rdir / "fig5_data_receipt.json").write_text(
                    json.dumps(
                        {
                            "canvas_mm": [W, H],
                            "total_words": total_words,
                            "panel_words": panel_words,
                            "g7_min_margin_mm": round(g7_min_margin, 4),
                            "ridge_means_kcal": {
                                "train_cb_733": round(float(cb_dg_all.mean()), 4),
                                "meas_cd_352": round(float(cd_dg_meas.mean()), 4),
                                "afp_pred_352": round(float(cd_dg_afp.mean()), 4),
                                "rf_pred_352": round(float(cd_dg_rf.mean()), 4),
                            },
                            "donor_ribbon_sb": {gk: [round(x, 4) for x in agg_donor("internal_family_cold", gk)] for gk, *_ in ribbon_groups},
                            "donor_ribbon_itc": {gk: [round(x, 4) for x in agg_donor("external_ITC", gk)] for gk, *_ in ribbon_groups},
                            "waterfalls": wf_rows,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )


def build_figure_6(receipt: dict) -> None:
    W, H = 172.0, 170.0
    CARD_BG, CARD_ROUND = WHITE, 1.6
    LETTER_DX, TITLE_DX, HEAD_TOP_DY = 2.4, 7.4, 5.0
    FS_LETTER, FS_TITLE, FS_SUB = 10.0, 8.0, 6.0
    LW_THIN, LW_MED, LW_BAR = 0.50, 0.75, 1.00
    RULE = RULE_COL
    RND_FILL = TRAIN_COL
    KDE_FILL = TRAIN_LIGHT
    C_GOLD = GUEST_COL

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (3.0, 89.0, 82.0, 78.0),
        "b": (87.0, 75.0, 82.0, 92.0),
        "c": (3.0, 3.0, 82.0, 84.0),
        "d": (87.0, 3.0, 82.0, 70.0),
    }

    rc_fig7 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "lines.solid_capstyle": "butt",
        "image.composite_image": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": "none",
    }

    fig7_ren_dir = FIG_ROOT / "assets_3d_cache" / "3d_renders_fig7"
    src_paths = {
        "conformal_coverage_summary": PROTO_RES / "conformal_and_calibration" / "conformal_coverage_summary.csv",
        "fewshot_maximin_summary": PROTO_RES / "conformal_and_calibration" / "fewshot_maximin_summary.csv",
        "c4_maximin_chemical_mechanism": PROTO_RES / "supramolecular_chemistry" / "c4_maximin_chemical_mechanism.csv",
        "c4_applicability_domain_physics": PROTO_RES / "supramolecular_chemistry" / "c4_applicability_domain_physics.csv",
        "c4_catalog_10reagent_panel": PROTO_RES / "supramolecular_chemistry" / "c4_catalog_10reagent_panel.csv",
        "c3_macrocycle_open_pore_audit": PROTO_RES / "supramolecular_chemistry" / "c3_macrocycle_open_pore_audit.csv",
        "mol3d_conformer_ledger": PROTO_RES / "complementarity_3d" / "mol3d_conformer_ledger.parquet",
        "external_itc_harmonized": UPGRADE_ROOT / "02_prototypes" / "inputs" / "external_itc_harmonized.csv",
        "external_base_preds": PROTO_RES / "conformal_and_calibration" / "conformal_stage_cache" / "external_base_preds.npz",
        "fig7_3d_render_receipt": fig7_ren_dir / "render_receipt.json",
    }

    p3_conf = pd.read_csv(src_paths["conformal_coverage_summary"])
    p3_fs = pd.read_csv(src_paths["fewshot_maximin_summary"])
    p4_mech = pd.read_csv(src_paths["c4_maximin_chemical_mechanism"], dtype=str)
    p4_ad = pd.read_csv(src_paths["c4_applicability_domain_physics"], dtype=str)
    p4_kit = pd.read_csv(src_paths["c4_catalog_10reagent_panel"], dtype=str)
    p4_c3 = pd.read_csv(src_paths["c3_macrocycle_open_pore_audit"], dtype=str)
    led_3d = pd.read_parquet(src_paths["mol3d_conformer_ledger"]).set_index("raw_smiles")
    ext_raw = pd.read_csv(src_paths["external_itc_harmonized"])
    ext = ext_raw[~ext_raw["is_repackaged_sampl6_9"].astype(bool)].reset_index(drop=True)
    npz = np.load(src_paths["external_base_preds"], allow_pickle=True)

    def one_f(df_s: pd.DataFrame, col: str, ctx: str) -> float:
        if len(df_s) != 1:
            raise ValueError(f"Expected 1 row for {ctx}, got {len(df_s)}")
        return float(df_s[col].iloc[0])

    if MODEL_STYLE["Naive_50_50"][:3] != (C_BLEND, "P", True):
        raise ValueError(f"A12 failed: MODEL_STYLE['Naive_50_50']={MODEL_STYLE['Naive_50_50']}")
    other_pairs = {(v[0], v[1], v[2]) for k, v in MODEL_STYLE.items() if k != "Naive_50_50"}
    fig7_extra_pairs = {
        (WHITE, "P", False),
        (RND_FILL, "P", True),
        (WHITE, "s", False),
        (C_GOLD, "P", True),
        (C_GINE, "X", True),
    }
    if other_pairs & fig7_extra_pairs:
        raise ValueError(f"A12 glyph collision with MODEL_STYLE: {other_pairs & fig7_extra_pairs}")

    cov_specs = [
        ("canonical", "double_cold", "overall", "zero_shot_inductive", "Double-cold (1,716)", (11.42, 88.00, 87.59, 3.07)),
        ("canonical", "double_cold", "s_lt_0.4", "zero_shot_inductive", "Double-cold, s < 0.4 (220)", (13.18, 91.82, 91.36, 3.38)),
        ("external_itc", "ext_itc_pair_disjoint_all_81", "overall", "zero_shot_inductive", "Pair-disjoint ITC (81)", (22.22, 88.89, 88.89, 3.12)),
        ("external_itc", "ext_itc_SAMPL7_9_unseen_modified_CDs_21", "overall", "zero_shot_inductive", "Modified CDs (21)", (19.05, 100.00, 100.00, 2.92)),
        ("external_itc", "ext_ood_cyclodextrin_all_itc_71", "overall", "zero_shot_inductive", "Ext. CD zero-shot (71)", (8.45, 88.73, 94.37, 3.76)),
        ("external_itc", "ext_ood_cyclodextrin_all_itc_71", "overall", "after_k10_maximin_ridge", "Ext. CD, k = 10", (25.04, 100.00, 100.00, 3.65)),
        ("external_itc", "ext_itc_SAMPL7_TrimerTrip_clip_16", "overall", "zero_shot_inductive", "TrimerTrip clip (16)", (25.00, 68.75, 56.25, 3.40)),
        ("external_itc", "ext_ood_cucurbituril_all_itc_48", "overall", "zero_shot_inductive", "Ext. CB/clip (48)", (6.25, 39.58, 50.00, 3.19)),
    ]
    cov_rows: list[dict] = []
    for sc_c, coh_c, st_c, cal_c, lbl_c, exp_4 in cov_specs:
        sub_c = p3_conf[
            (p3_conf["scope"] == sc_c)
            & (p3_conf["regime_or_cohort"] == coh_c)
            & (p3_conf["similarity_stratum"] == st_c)
            & (p3_conf["calibration_state"] == cal_c)
            & (p3_conf["model"] == "Naive_50_50")
            & (p3_conf["nominal_coverage_pct"] == 90.0)
        ]
        sd_pct = one_f(sub_c[sub_c["uncertainty_method"] == "Naive_5Seed_Gaussian_SD"], "empirical_coverage_pct", f"sd:{lbl_c}")
        ho_pct = one_f(sub_c[sub_c["uncertainty_method"] == "Unweighted_Cold_Conformal"], "empirical_coverage_pct", f"ho:{lbl_c}")
        lo_pct = one_f(sub_c[sub_c["uncertainty_method"] == "Similarity_Weighted_Cold_Conformal"], "empirical_coverage_pct", f"lo:{lbl_c}")
        lo_hw = one_f(sub_c[sub_c["uncertainty_method"] == "Similarity_Weighted_Cold_Conformal"], "median_half_width_kcal_mol", f"hw:{lbl_c}")
        got_4 = (round(sd_pct, 2), round(ho_pct, 2), round(lo_pct, 2), round(lo_hw, 2))
        if got_4 != exp_4:
            raise ValueError(f"A1/A2 mismatch on {lbl_c}: got {got_4} vs {exp_4}")
        cov_rows.append(
            {
                "label": lbl_c,
                "sd_pct": sd_pct,
                "homosc_pct": ho_pct,
                "local_pct": lo_pct,
                "local_hw_kcal": lo_hw,
                "printed_hw": f"{lo_hw:.2f}",
            }
        )
    sd_vals = [r["sd_pct"] for r in cov_rows]
    if round(min(sd_vals), 2) != 6.25 or round(max(sd_vals), 2) != 25.04:
        raise ValueError(f"A1 SD range mismatch: {min(sd_vals)}..{max(sd_vals)}")

    if len(ext) != 208:
        raise ValueError(f"A3 failed: len(ext)={len(ext)}")
    cd_idx = np.flatnonzero((ext["assay_technique"].to_numpy() == "ITC") & (ext["host_family"].to_numpy() == "cyclodextrin"))
    if len(cd_idx) != 71:
        raise ValueError(f"A3 failed: len(cd_idx)={len(cd_idx)}")

    y_all = ext["log10_Ka_std"].to_numpy(dtype=np.float64)
    rf_nocd = npz["suprabench_no_cyclodextrin_2031__PAIR_RF"].astype(np.float64)[:, cd_idx]
    afp_nocd = npz["suprabench_no_cyclodextrin_2031__AttentiveFP"].astype(np.float64)[:, cd_idx]
    bl_nocd = 0.5 * rf_nocd + 0.5 * afp_nocd
    bl_ens = np.mean(bl_nocd, axis=0)
    y_cd = y_all[cd_idx]

    fps_ext = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
        for s in ext["guest_smiles"].tolist()
    ]
    g_self_sim = np.vstack([np.array(DataStructs.BulkTanimotoSimilarity(fp, fps_ext), dtype=np.float64) for fp in fps_ext])
    groups = ext["stereo_agnostic_op_guest_smiles"].to_numpy()[cd_idx]
    guest_rep: dict[str, int] = {}
    for g_str, full_i in zip(groups, cd_idx):
        guest_rep.setdefault(str(g_str), int(full_i))
    guests = np.unique(groups)
    if len(guests) != 38:
        raise ValueError(f"A3 failed: len(guests)={len(guests)}")
    guest_rows = {g_str: np.flatnonzero(groups == g_str) for g_str in guests}
    reps = np.array([guest_rep[str(g_str)] for g_str in guests], dtype=np.int64)
    distances = 1.0 - g_self_sim[np.ix_(reps, reps)]

    def select_guests_maximin(k_n: int, cand: np.ndarray, dist: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        chosen = [int(rng.integers(0, len(cand)))]
        min_d = dist[chosen[0]].copy()
        min_d[chosen[0]] = -1.0
        for _ in range(1, k_n):
            ties = np.flatnonzero(min_d >= np.max(min_d) - 1e-6)
            nxt = int(rng.choice(ties))
            chosen.append(nxt)
            min_d = np.minimum(min_d, dist[nxt])
            min_d[chosen] = -1.0
        return cand[np.array(chosen, dtype=np.int64)]

    def fit_apply_ridge_slope1(x_c: np.ndarray, y_c: np.ndarray, x_e: np.ndarray, lam: float = 2.0) -> np.ndarray:
        xm = np.mean(x_c, axis=-1, keepdims=True)
        ym = np.mean(y_c)
        dx = x_c - xm
        dy = y_c - ym
        sxx = np.sum(dx * dx, axis=-1, keepdims=True)
        sxy = np.sum(dx * dy, axis=-1, keepdims=True)
        beta = (sxy + lam) / (sxx + lam)
        return ym + beta * (x_e - xm)

    rng_10 = np.random.default_rng(20261206 + 10 * 1000)
    draws_10 = []
    for _ in range(1500):
        ch_g = select_guests_maximin(10, guests, distances, rng_10)
        cal_i = np.array([rng_10.choice(guest_rows[g_str]) for g_str in ch_g], dtype=np.int64)
        ev_i = np.flatnonzero(~np.isin(groups, ch_g))
        draws_10.append((cal_i, ev_i))

    r2_5seed_10 = np.zeros(1500, dtype=np.float64)
    mae_5seed_10 = np.zeros(1500, dtype=np.float64)
    ens_stats_10: list[tuple[float, float, float, np.ndarray]] = []
    for di, (cal_i, ev_i) in enumerate(draws_10):
        adj_5 = fit_apply_ridge_slope1(bl_nocd[:, cal_i], y_cd[cal_i], bl_nocd[:, ev_i], lam=2.0)
        res_5 = y_cd[ev_i] - adj_5
        tot_e = float(np.sum((y_cd[ev_i] - np.mean(y_cd[ev_i])) ** 2))
        r2_5seed_10[di] = float(np.mean(1.0 - np.sum(res_5 * res_5, axis=1) / tot_e))
        mae_5seed_10[di] = float(np.mean(np.abs(res_5))) * KCAL

        adj_ens = fit_apply_ridge_slope1(bl_ens[None, cal_i], y_cd[cal_i], bl_ens[None, ev_i], lam=2.0)[0]
        r2_e = r2_std(y_cd[ev_i], adj_ens)
        dg_meas_e = -KCAL * y_cd[ev_i]
        dg_pred_e = -KCAL * adj_ens
        mae_e = float(np.mean(np.abs(dg_pred_e - dg_meas_e)))
        bias_e = float(np.mean(dg_pred_e - dg_meas_e))
        ens_stats_10.append((r2_e, mae_e, bias_e, adj_ens))

    med_r2_10 = float(np.median(r2_5seed_10))
    med_mae_10 = float(np.median(mae_5seed_10))
    if abs(med_r2_10 - 0.3936) > 0.002 or abs(med_mae_10 - 0.7966) > 0.015:
        raise ValueError(f"A4 failed: med_r2={med_r2_10:.5f}, med_mae={med_mae_10:.5f}")

    ad_ext = p4_ad[(p4_ad["record_type"] == "summary") & (p4_ad["scope"] == "external_ITC")]
    zs_cd_ad = ad_ext[(ad_ext["cohort"] == "ext_ood_cyclodextrin_all_itc_71") & (ad_ext["calibration_state"] == "zero_shot")]
    k10_cd_ad = ad_ext[(ad_ext["cohort"] == "ext_ood_cyclodextrin_all_itc_71") & (ad_ext["calibration_state"] == "k10_maximin_ridge_slope1")]
    csv_zs_bias = one_f(zs_cd_ad, "bias_pred_minus_obs_kcal_mol", "A6_zs_bias")
    csv_k10_bias = one_f(k10_cd_ad, "bias_pred_minus_obs_kcal_mol", "A6_k10_bias")
    csv_zs_r2 = one_f(zs_cd_ad, "r2", "A8_zs_r2")
    if abs(csv_zs_bias - (-1.8779)) > 5e-4 or abs(csv_k10_bias - 0.1852) > 5e-4 or abs(csv_zs_r2 - (-2.5255)) > 5e-4:
        raise ValueError(f"A6/A8 CSV bias/R2 mismatch: {csv_zs_bias}, {csv_k10_bias}, {csv_zs_r2}")

    best_di = min(
        range(1500),
        key=lambda i: (
            ((ens_stats_10[i][0] - 0.393619) / 0.015) ** 2
            + ((ens_stats_10[i][1] - 0.796573) / 0.025) ** 2
            + ((ens_stats_10[i][2] - csv_k10_bias) / 0.06) ** 2
        ),
    )
    cal_rep, ev_rep = draws_10[best_di]
    rep_r2, rep_mae, rep_bias, rep_adj_ens = ens_stats_10[best_di]
    if (
        len(cal_rep) != 10
        or abs(rep_r2 - 0.394) > 0.02
        or abs(rep_mae - 0.80) > 0.03
        or abs(rep_bias - 0.1852) > 0.10
    ):
        raise ValueError(f"A5 failed on draw {best_di}: R2={rep_r2:.4f}, MAE={rep_mae:.4f}, bias={rep_bias:.4f}")

    dg_meas_71 = -KCAL * y_cd
    dg_zs_71 = -KCAL * bl_ens
    res_zs_71 = dg_zs_71 - dg_meas_71
    if abs(float(np.mean(res_zs_71)) - csv_zs_bias) > 1e-5:
        raise ValueError(f"A6 zero-shot residual mean mismatch: {np.mean(res_zs_71)} vs {csv_zs_bias}")
    res_cal_ev = (-KCAL * rep_adj_ens) - dg_meas_71[ev_rep]

    mech_cd = p4_mech[
        (p4_mech["record_type"] == "summary")
        & (p4_mech["cohort"] == "ext_ood_cyclodextrin_all_itc_71")
        & (p4_mech["model"] == "Naive_50_50")
    ].copy()
    curve_data: dict[tuple[str, int], dict[str, float]] = {}
    for des_k in ("fp_maximin", "random"):
        for kv in (5, 10):
            sub_mc = mech_cd[(mech_cd["design"] == des_k) & (mech_cd["k_labels"].astype(float) == float(kv))]
            r2_med = one_f(sub_mc, "r2", f"mc_r2:{des_k}:{kv}")
            r2_lo = one_f(sub_mc, "r2_p025", f"mc_lo:{des_k}:{kv}")
            r2_hi = one_f(sub_mc, "r2_p975", f"mc_hi:{des_k}:{kv}")
            fs_chk = one_f(
                p3_fs[
                    (p3_fs["scope"] == "external_itc")
                    & (p3_fs["cohort"] == "ext_ood_cyclodextrin_all_itc_71")
                    & (p3_fs["estimator"] == "ridge_slope1")
                    & (p3_fs["model"] == "Naive_50_50")
                    & (p3_fs["design"] == des_k)
                    & (p3_fs["k_labels"] == kv)
                ],
                "r2_median_5seed_mean",
                f"p3fs:{des_k}:{kv}",
            )
            if abs(r2_med - fs_chk) > 1e-6:
                raise ValueError(f"A8 curve median mismatch {des_k} k={kv}: {r2_med} vs {fs_chk}")
            curve_data[(des_k, kv)] = {"median": r2_med, "p025": r2_lo, "p975": r2_hi}

    kit_curve_df = p4_kit[p4_kit["record_type"] == "calibration_curve"].copy()
    kit_curve_df["k_int"] = kit_curve_df["k_labels"].astype(float).round().astype(int)
    kit_seq: list[tuple[int, float]] = []
    for k_step in range(1, 11):
        rk = one_f(kit_curve_df[kit_curve_df["k_int"] == k_step], "r2", f"kit_k:{k_step}")
        kit_seq.append((k_step, rk))
    if round(kit_seq[4][1], 2) != -1.16 or round(kit_seq[9][1], 3) != -0.794:
        raise ValueError(f"A8 kit trajectory mismatch: k5={kit_seq[4]}, k10={kit_seq[9]}")

    def active_smi(raw_s: str) -> str:
        mol_r = Chem.MolFromSmiles(raw_s)
        frags = Chem.GetMolFrags(mol_r, asMols=True)
        mf = max(frags, key=lambda f: (f.GetNumHeavyAtoms(), f.GetNumAtoms()))
        return Chem.MolToSmiles(mf, isomericSmiles=True)

    g_sel_p4 = {str(r["active_smiles"]): r for _, r in p4_c3[p4_c3["record_type"] == "guest"].iterrows()}
    act_led: dict[str, dict] = {}
    for raw_k, row_l in led_3d.iterrows():
        act_led.setdefault(active_smi(str(raw_k)), row_l.to_dict())

    ext_vols = np.zeros(len(ext), dtype=np.float32)
    for idx_e, smi_e in enumerate(ext["guest_smiles"].astype(str).tolist()):
        rec_e = led_3d.loc[smi_e].to_dict() if smi_e in led_3d.index else dict(act_led[active_smi(smi_e)])
        sel_e = g_sel_p4.get(active_smi(smi_e))
        if sel_e is not None and str(sel_e["status"]) != "singleconf_fragment_assembly_retained":
            raw_v = str(sel_e["vol_3d"])
            ext_vols[idx_e] = np.float32(np.nan) if raw_v in ("not_applicable", "undefined", "", "nan") else np.float32(float(raw_v))
        else:
            raw_r = str(rec_e["vol_3d"])
            ext_vols[idx_e] = np.float32(np.nan) if raw_r in ("not_applicable", "undefined", "", "nan") else np.float32(float(raw_r))

    cd_vols = ext_vols[cd_idx].astype(np.float64)
    cd_vols_fin = cd_vols[np.isfinite(cd_vols)]
    if len(cd_vols_fin) < 65:
        raise ValueError(f"Too few finite volumes in 71-row external CD ITC pool: {len(cd_vols_fin)}")
    pool_vol_max = float(np.ptp(cd_vols_fin))
    pool_dg_max = float(np.ptp(dg_meas_71))
    if pool_vol_max < 282.10 or pool_dg_max < 5.002:
        raise ValueError(f"A9 pool maxima too small: vol={pool_vol_max}, dg={pool_dg_max}")

    sub_k5_max = mech_cd[(mech_cd["design"] == "fp_maximin") & (mech_cd["k_labels"].astype(float) == 5.0)]
    sub_k5_rnd = mech_cd[(mech_cd["design"] == "random") & (mech_cd["k_labels"].astype(float) == 5.0)]
    k5_max_chg = one_f(sub_k5_max, "n_charge_classes", "k5_max_chg")
    k5_rnd_chg = one_f(sub_k5_rnd, "n_charge_classes", "k5_rnd_chg")
    k5_max_scf = one_f(sub_k5_max, "n_scaffold_classes", "k5_max_scf")
    k5_rnd_scf = one_f(sub_k5_rnd, "n_scaffold_classes", "k5_rnd_scf")
    k5_max_vol = one_f(sub_k5_max, "guest_volume_A3_span", "k5_max_vol")
    k5_rnd_vol = one_f(sub_k5_rnd, "guest_volume_A3_span", "k5_rnd_vol")
    k5_max_dg = one_f(sub_k5_max, "experimental_deltaG_span_kcal_mol", "k5_max_dg")
    k5_rnd_dg = one_f(sub_k5_rnd, "experimental_deltaG_span_kcal_mol", "k5_rnd_dg")

    kit_probes_df = p4_kit[p4_kit["record_type"] == "probe"].copy()
    kit_probes_df["rank_int"] = kit_probes_df["probe_rank_1_to_10"].astype(float).round().astype(int)
    kit_probes_df = kit_probes_df.sort_values("rank_int").reset_index(drop=True)
    if len(kit_probes_df) != 10:
        raise ValueError(f"Expected 10 kit probes, got {len(kit_probes_df)}")
    kit_k10_ids = json.loads(str(kit_curve_df[kit_curve_df["k_int"] == 10]["calibration_row_ids_json"].iloc[0]))
    if not set(int(i) for i in kit_k10_ids).issubset(set(int(i) for i in cd_idx.tolist())):
        raise ValueError("A9 failed: kit calibration rows are not a subset of cd_idx")
    kit_k5_df = kit_probes_df[kit_probes_df["rank_int"] <= 5]
    kit_k5_ids = json.loads(str(kit_curve_df[kit_curve_df["k_int"] == 5]["calibration_row_ids_json"].iloc[0]))
    if kit_k5_ids != [int(round(float(x))) for x in kit_k5_df["source_row_index_208"].tolist()]:
        raise ValueError("Kit k=5 row indices mismatch probe table")
    if set(kit_k5_df["guest_volume_basis"].tolist()) != {"retained_3d_volume"}:
        raise ValueError(f"Kit k=5 volume basis mismatch: {kit_k5_df['guest_volume_basis'].tolist()}")
    if np.max(np.abs(ext_vols[kit_k5_ids] - kit_k5_df["guest_volume_A3"].astype(float).to_numpy())) > 1e-4:
        raise ValueError("A9 volume-basis parity failed between ext_vols and kit_k5_df")

    mech_cd_draws_k5 = p4_mech[
        (p4_mech["record_type"] == "draw")
        & (p4_mech["cohort"] == "ext_ood_cyclodextrin_all_itc_71")
        & (p4_mech["model"] == "Naive_50_50")
        & (p4_mech["k_labels"].astype(float) == 5.0)
    ]
    for des_chk, exp_v in [("fp_maximin", k5_max_vol), ("random", k5_rnd_vol)]:
        sub_dr = mech_cd_draws_k5[mech_cd_draws_k5["design"] == des_chk]
        if len(sub_dr) != 1500:
            raise ValueError(f"Expected 1500 k=5 draws for {des_chk}, got {len(sub_dr)}")
        spans_recomp = []
        for j_ids in sub_dr["calibration_row_ids_json"].tolist():
            vv_d = ext_vols[json.loads(str(j_ids))].astype(np.float64)
            vv_f = vv_d[np.isfinite(vv_d)]
            spans_recomp.append(float(np.ptp(vv_f)))
        med_recomp = float(np.median(spans_recomp))
        if abs(med_recomp - exp_v) > 1e-4:
            raise ValueError(f"A9 two-sided volume replay mismatch on {des_chk}: {med_recomp} vs {exp_v}")

    i_vmin = int(cd_idx[int(np.nanargmin(cd_vols))])
    i_vmax = int(cd_idx[int(np.nanargmax(cd_vols))])
    pool_vol_extremes = {
        "min_vol_A3": round(float(ext_vols[i_vmin]), 3),
        "min_guest": str(ext.loc[i_vmin, "guest_name"]),
        "max_vol_A3": round(float(ext_vols[i_vmax]), 3),
        "max_guest": str(ext.loc[i_vmax, "guest_name"]),
    }

    k5_kit_chg = float(kit_k5_df["charge_pH7_4"].astype(float).round().nunique())
    k5_kit_scf = float(kit_k5_df["scaffold_class"].astype(str).nunique())
    k5_kit_vol = float(np.ptp(ext_vols[kit_k5_ids]))
    k5_kit_dg = float(np.ptp(-KCAL * y_all[kit_k5_ids]))

    kit_scf_counts = kit_probes_df["scaffold_class"].value_counts().to_dict()
    kit_comp_4 = [
        int(kit_scf_counts.get("acyclic_aliphatic", 0)),
        int(kit_scf_counts.get("monocyclic_alicyclic", 0)),
        int(kit_scf_counts.get("aromatic", 0)),
        int(kit_scf_counts.get("polycyclic_cage", 0) + kit_scf_counts.get("bicyclic_or_cage", 0)),
    ]
    if (
        (int(k5_max_chg), int(k5_rnd_chg), int(k5_kit_chg)) != (3, 2, 3)
        or (int(k5_max_scf), int(k5_rnd_scf), int(k5_kit_scf)) != (4, 3, 3)
        or abs(k5_max_vol - 222.53) > 0.05
        or abs(k5_rnd_vol - 152.73) > 0.05
        or abs(k5_max_dg - 3.894) > 0.01
        or abs(k5_rnd_dg - 3.044) > 0.01
        or kit_comp_4 != [6, 3, 1, 0]
    ):
        raise ValueError("A9 span or kit composition check failed")

    ren_rec7 = json.loads(src_paths["fig7_3d_render_receipt"].read_text(encoding="utf-8"))
    rec7_by_name = {it["name"]: it for it in ren_rec7["items"]}
    probe_specs = [
        ("fig7_hexylammonium", "hexylammonium", "acyclic, +1", "CCCCCCN", 6, 13.8),
        ("fig7_cyclooctanol", "cyclooctanol", "monocyclic, 0", "OC1CCCCCCC1", 3, 32.9),
        ("fig7_benzoate", "benzoate", "aromatic, −1", "O=C(O)c1ccccc1", 1, 52.0),
        ("fig7_rimantadine", "rimantadine", "cage, +1", "CC(N)C12CC3CC(CC(C3)C1)C2", 0, 71.1),
    ]
    pool_guest_set = set(str(g) for g in guests.tolist())
    probe_imgs: dict[str, tuple[np.ndarray, float]] = {}
    probe_receipt_rows: list[dict] = []
    for p_key, p_lbl, p_cls, p_grp, p_kcnt, _ in probe_specs:
        if p_grp not in pool_guest_set:
            raise ValueError(f"A10 failed: probe {p_lbl} ({p_grp}) is NOT in the 38-guest external CD ITC pool")
        it7 = rec7_by_name[p_key]
        png7 = fig7_ren_dir / it7["png"]
        sha7 = hashlib.sha256(png7.read_bytes()).hexdigest()
        if sha7 != it7["png_sha256"] or list(it7["px"]) != [264, 264] or abs(float(it7["px_per_A"]) - 24.0) > 0.05:
            raise ValueError(f"A10 render integrity failure on {p_key}: {it7}")
        arr7 = np.asarray(Image.open(png7).convert("RGBA"))
        ys7, _ = np.where(arr7[:, :, 3] > 10)
        dy_n = (0.5 * (float(ys7.min()) + float(ys7.max())) - 0.5 * (arr7.shape[0] - 1)) / float(arr7.shape[0])
        probe_imgs[p_key] = (arr7, dy_n)
        probe_receipt_rows.append(
            {
                "name": p_key,
                "label": p_lbl,
                "class_line": p_cls,
                "pool_guest_group": p_grp,
                "kit_count": p_kcnt,
                "px": [264, 264],
                "png_sha256": sha7,
            }
        )

    ad_specs = [
        ("CD_canonical", "Native α/β/γ-CD", True),
        ("OA_TEMOA", "OA/TEMOA", True),
        ("WP6", "WP6 pillar[6]arene", True),
        ("CB8", "CB[8]", True),
        ("TrimerTrip_acyclic_clip", "TrimerTrip clip", True),
        ("CB7", "CB[7]", False),
    ]
    ad_rows: list[dict] = []
    for coh_d, lbl_d, has_k10 in ad_specs:
        r_zs = ad_ext[(ad_ext["cohort"] == coh_d) & (ad_ext["calibration_state"] == "zero_shot")]
        r_k10 = ad_ext[(ad_ext["cohort"] == coh_d) & (ad_ext["calibration_state"] == "k10_maximin_ridge_slope1")]
        m_zs = one_f(r_zs, "mae_kcal_mol", f"ad_zs:{coh_d}")
        n_zs = int(round(one_f(r_zs, "n_eval", f"ad_nzs:{coh_d}")))
        ng_zs = int(round(one_f(r_zs, "n_guest_groups", f"ad_ng:{coh_d}")))
        st_k10 = str(r_k10["status"].iloc[0])
        if has_k10:
            if st_k10 != "evaluated":
                raise ValueError(f"A11 expected evaluated for {coh_d}, got {st_k10}")
            m_k10 = one_f(r_k10, "mae_kcal_mol", f"ad_k10:{coh_d}")
            r2_k10 = one_f(r_k10, "r2", f"ad_r2:{coh_d}")
            n_k10 = int(round(one_f(r_k10, "n_eval", f"ad_n:{coh_d}")))
            r2_str = "0.00" if abs(r2_k10) < 0.005 else fmt(r2_k10, 2, plus=(r2_k10 > 0))
            ad_rows.append(
                {
                    "cohort": coh_d,
                    "label": lbl_d,
                    "status": st_k10,
                    "zs_mae": m_zs,
                    "k10_mae": m_k10,
                    "k10_r2": r2_k10,
                    "printed_r2": r2_str,
                    "n_heldout": n_k10,
                }
            )
        else:
            if st_k10 != "insufficient_guest_groups" or ng_zs != 8 or n_zs != 8 or round(m_zs, 2) != 9.07:
                raise ValueError(f"A11 CB7 check failed: status={st_k10}, ng_zs={ng_zs}, n_zs={n_zs}, mae={m_zs}")
            ad_rows.append(
                {
                    "cohort": coh_d,
                    "label": lbl_d,
                    "status": st_k10,
                    "zs_mae": m_zs,
                    "k10_mae": None,
                    "k10_r2": None,
                    "printed_r2": "",
                    "n_heldout": None,
                    "n_guest_groups_zs": ng_zs,
                    "n_records_zs": n_zs,
                }
            )

    with plt.rc_context(rc_fig7):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
            rot: float = 0.0,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, rotation=rot, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def draw_mk(
            panel: str,
            gx: float,
            gy: float,
            mk: str,
            ms: float,
            mfc: str,
            mec: str,
            mew: float = LW_THIN,
            z: int = 5,
            obs_r: float = 0.58,
        ) -> None:
            ax.plot([gx], [gy], marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z)
            if obs_r > 0:
                panel_obstacles[panel].append((f"mk:{mk}:{gx:.1f}:{gy:.1f}", (gx - obs_r, gy - obs_r, gx + obs_r, gy + obs_r)))

        card("a", "Empirical 90% interval coverage")
        draw_mk("a", 6.4, 156.5, "X", 3.8, C_GINE, INK, obs_r=0.52)
        t_a1 = T("a", 7.9, 155.7, "5-seed SD", FS_SUB, INK)
        x_a2 = float(t_a1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 2.8
        t_a2 = T("a", x_a2, 155.7, "inner-fold:", FS_SUB, MUTED)
        x_tk = float(t_a2.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 1.5
        ax.plot([x_tk, x_tk], [155.2, 157.8], color=INK, lw=LW_BAR, zorder=5)
        panel_obstacles["a"].append(("leg_homosc_tk", (x_tk - 0.25, 155.2, x_tk + 0.25, 157.8)))
        t_a3 = T("a", x_tk + 1.1, 155.7, "homoscedastic", FS_SUB, INK)
        x_a4 = float(t_a3.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 2.8
        draw_mk("a", x_a4, 156.5, "P", 4.0, C_BLEND, INK, obs_r=0.55)
        T("a", x_a4 + 1.5, 155.7, "local", FS_SUB, INK)

        ax0_a, ax1_a = 32.8, 74.8
        ay0_a, ay1_a = 98.2, 147.0

        def xa(pct_v: float) -> float:
            return ax0_a + 0.406 * pct_v

        ax.add_patch(Rectangle((ax0_a, ay0_a), ax1_a - ax0_a, ay1_a - ay0_a, fc=WHITE, ec="none", zorder=1))
        ax.add_patch(Rectangle((xa(85.0), ay0_a), xa(95.0) - xa(85.0), ay1_a - ay0_a, fc=ACCEPT_BG, ec="none", zorder=2))
        ax.plot([xa(90.0), xa(90.0)], [ay0_a, ay1_a], color=INK, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
        T("a", xa(90.0), 148.0, "90%", FS_SUB, INK, weight="bold", ha="center")
        T("a", 82.6, 148.0, "local ±", FS_SUB, MUTED, ha="right")

        for tk_a in [25, 50, 75, 100]:
            ax.plot([xa(float(tk_a)), xa(float(tk_a))], [ay0_a, ay1_a], color=GRID_GRAY, lw=LW_THIN, zorder=1)
        ax.plot([ax0_a, ax1_a], [111.15, 111.15], color=RULE, lw=LW_THIN, zorder=2)

        cov_ys = [143.6, 137.9, 132.2, 126.5, 120.8, 115.1, 107.2, 101.5]
        for r_c, ry_a in zip(cov_rows, cov_ys):
            T("a", 31.4, ry_a - 0.75, r_c["label"], FS_SUB, INK, ha="right")
            ax.plot([ax0_a, ax1_a], [ry_a, ry_a], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            for p_chk in (r_c["sd_pct"], r_c["homosc_pct"], r_c["local_pct"]):
                if not (0.0 <= p_chk <= 100.0):
                    raise ValueError(f"A7 coverage out of [0,100]: {p_chk}")
            draw_mk("a", xa(r_c["sd_pct"]), ry_a, "X", 4.0, C_GINE, INK, z=4, obs_r=0.58)
            draw_mk("a", xa(r_c["local_pct"]), ry_a, "P", 4.2, C_BLEND, INK, z=5, obs_r=0.60)
            xh_tk = xa(r_c["homosc_pct"])
            ax.plot([xh_tk, xh_tk], [ry_a - 1.3, ry_a + 1.3], color=INK, lw=LW_BAR, zorder=6)
            T("a", 82.6, ry_a - 0.75, r_c["printed_hw"], FS_SUB, MUTED, ha="right")

        ax.plot([ax0_a, ax1_a], [ay0_a, ay0_a], color=MUTED, lw=LW_MED, zorder=3)
        for tk_a in [0, 25, 50, 75, 100]:
            xt_a = xa(float(tk_a))
            ax.plot([xt_a, xt_a], [ay0_a - 1.0, ay0_a], color=MUTED, lw=LW_MED, zorder=3)
            if tk_a in (0, 50, 100):
                T("a", xt_a, 95.0, f"{tk_a}", FS_SUB, MUTED, ha="center")
        T("a", 0.5 * (ax0_a + ax1_a), 91.4, "empirical 90% coverage (%)", FS_SUB, MUTED, ha="center")

        card("b", "External CD ITC de-biasing (n = 71)")
        draw_mk("b", 90.4, 156.5, "P", 3.5, WHITE, C_BLEND, obs_r=0.50)
        tb1 = T("b", 91.9, 155.7, f"zero-shot (bias {fmt(csv_zs_bias, 2)})", FS_SUB, INK)
        xb2 = float(tb1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 2.2
        draw_mk("b", xb2, 156.5, "P", 3.7, C_GOLD, INK, obs_r=0.52)
        tb2 = T("b", xb2 + 1.5, 155.7, "10 labels", FS_SUB, INK)
        xb3 = float(tb2.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 2.2
        draw_mk("b", xb3, 156.5, "P", 3.9, C_BLEND, INK, obs_r=0.55)
        T("b", xb3 + 1.5, 155.7, f"k = 10 (bias {fmt(csv_k10_bias, 2, plus=True)})", FS_SUB, INK)

        bx0, bx1 = 102.5, 152.5
        by0, by1 = 85.0, 151.0
        mx0, mx1 = 154.5, 165.8

        def sx_b(m_dg: float) -> float:
            return bx0 + (bx1 - bx0) * (m_dg - (-7.0)) / (-0.8 - (-7.0))

        def sy_b(r_dg: float) -> float:
            return by0 + (by1 - by0) * (r_dg - (-7.0)) / (3.0 - (-7.0))

        if (
            float(np.min(dg_meas_71)) < -6.9
            or float(np.max(dg_meas_71)) > -0.9
            or float(np.min(res_zs_71)) < -6.85
            or float(np.max(res_zs_71)) > 2.85
            or float(np.min(res_cal_ev)) < -6.85
            or float(np.max(res_cal_ev)) > 2.85
        ):
            raise ValueError("A7 Panel b residual or measured dG out of plot bounds")

        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc=WHITE, ec="none", zorder=1))
        ax.add_patch(Rectangle((mx0, by0), mx1 - mx0, by1 - by0, fc=WHITE, ec="none", zorder=1))
        ax.add_patch(Rectangle((bx0, sy_b(-1.0)), bx1 - bx0, sy_b(1.0) - sy_b(-1.0), fc=ACCEPT_BG, ec="none", zorder=2))
        ax.add_patch(Rectangle((mx0, sy_b(-1.0)), mx1 - mx0, sy_b(1.0) - sy_b(-1.0), fc=ACCEPT_BG, ec="none", zorder=2))
        ax.plot([bx0, bx1], [sy_b(0.0), sy_b(0.0)], color=INK, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
        ax.plot([mx0, mx1], [sy_b(0.0), sy_b(0.0)], color=INK, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)

        for tx_b in [-6, -4, -2]:
            ax.plot([sx_b(float(tx_b)), sx_b(float(tx_b))], [by0, by1], color=GRID_GRAY, lw=LW_THIN, zorder=1)
        for ty_b in [-6, -4, -2, 2]:
            ax.plot([bx0, bx1], [sy_b(float(ty_b)), sy_b(float(ty_b))], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            ax.plot([mx0, mx1], [sy_b(float(ty_b)), sy_b(float(ty_b))], color=GRID_GRAY, lw=LW_THIN, zorder=1)

        cal_set = set(int(i) for i in cal_rep.tolist())
        for idx_ev, r_cal in zip(ev_rep.tolist(), res_cal_ev.tolist()):
            xp_i = sx_b(float(dg_meas_71[idx_ev]))
            ax.plot([xp_i, xp_i], [sy_b(float(res_zs_71[idx_ev])), sy_b(float(r_cal))], color=RULE, lw=LW_THIN, zorder=3)

        for idx_all in range(71):
            if idx_all not in cal_set:
                draw_mk(
                    "b",
                    sx_b(float(dg_meas_71[idx_all])),
                    sy_b(float(res_zs_71[idx_all])),
                    "P",
                    3.0,
                    WHITE,
                    C_BLEND,
                    z=4,
                    obs_r=0.0,
                )
        for idx_ev, r_cal in zip(ev_rep.tolist(), res_cal_ev.tolist()):
            draw_mk(
                "b",
                sx_b(float(dg_meas_71[idx_ev])),
                sy_b(float(r_cal)),
                "P",
                3.8,
                C_BLEND,
                INK,
                z=5,
                obs_r=0.0,
            )
        for idx_c in cal_rep.tolist():
            draw_mk(
                "b",
                sx_b(float(dg_meas_71[idx_c])),
                sy_b(float(res_zs_71[idx_c])),
                "P",
                3.7,
                C_GOLD,
                INK,
                z=6,
                obs_r=0.0,
            )

        r_grid = np.linspace(-7.0, 3.0, 220)
        kde_zs = stats.gaussian_kde(res_zs_71[ev_rep])(r_grid)
        kde_cal = stats.gaussian_kde(res_cal_ev)(r_grid)
        d_max = float(max(kde_zs.max(), kde_cal.max()))
        y_kde = np.array([sy_b(float(rv)) for rv in r_grid])
        x_k_zs = mx0 + 9.8 * (kde_zs / d_max)
        x_k_cal = mx0 + 9.8 * (kde_cal / d_max)
        poly_cal = [(mx0, float(y_kde[0])), *zip(x_k_cal.tolist(), y_kde.tolist()), (mx0, float(y_kde[-1]))]
        ax.add_patch(Polygon(poly_cal, closed=True, fc=KDE_FILL, ec="none", zorder=3))
        ax.plot(x_k_zs, y_kde, color=C_BLEND, lw=LW_MED, ls=(0, (3.2, 2.0)), zorder=4)
        ax.plot(x_k_cal, y_kde, color=C_BLEND, lw=LW_BAR, zorder=5)
        ax.plot([mx0, mx0], [by0, by1], color=MUTED, lw=LW_MED, zorder=5)

        ax.plot([bx0, bx1], [by0, by0], color=MUTED, lw=LW_MED, zorder=5)
        ax.plot([bx0, bx0], [by0, by1], color=MUTED, lw=LW_MED, zorder=5)
        for tx_b in [-6, -4, -2]:
            xt_b = sx_b(float(tx_b))
            ax.plot([xt_b, xt_b], [by0 - 1.0, by0], color=MUTED, lw=LW_MED, zorder=5)
            T("b", xt_b, 81.8, f"−{abs(tx_b)}", FS_SUB, MUTED, ha="center")
        T("b", 0.5 * (bx0 + bx1), 78.2, "measured ΔG° (kcal/mol)", FS_SUB, MUTED, ha="center")

        for ty_b in [-6, -4, -2, 0, 2]:
            yt_b = sy_b(float(ty_b))
            ax.plot([bx0 - 1.0, bx0], [yt_b, yt_b], color=MUTED, lw=LW_MED, zorder=5)
            tl_b = "0" if ty_b == 0 else (f"+{ty_b}" if ty_b > 0 else f"−{abs(ty_b)}")
            T("b", 101.1, yt_b - 0.75, tl_b, FS_SUB, MUTED, ha="right")
        T("b", 92.2, 0.5 * (by0 + by1), "predicted − measured ΔG° (kcal/mol)", FS_SUB, MUTED, ha="center", va="center", rot=90.0)

        card("c", "Calibration design: R² and k = 5 span")
        draw_mk("c", 6.4, 76.5, "P", 3.9, C_BLEND, INK, obs_r=0.55)
        tc1 = T("c", 7.9, 75.7, "Maximin", FS_SUB, INK)
        xc2 = float(tc1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 3.0
        draw_mk("c", xc2, 76.5, "P", 3.9, RND_FILL, C_BLEND, obs_r=0.55)
        tc2 = T("c", xc2 + 1.5, 75.7, "random", FS_SUB, INK)
        xc3 = float(tc2.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 3.0
        draw_mk("c", xc3, 76.5, "s", 3.0, WHITE, C_GINE, mew=LW_MED, obs_r=0.45)
        T("c", xc3 + 1.5, 75.7, "catalog kit (no cage)", FS_SUB, INK)

        cx0, cx1 = 15.0, 43.7
        cy0, cy1 = 36.2, 72.2
        c_step_k = 27.8 / 11.3

        def xc_k(kv: float) -> float:
            return cx0 + c_step_k * (kv + 0.6)

        def yc_r2(rv: float) -> float:
            return cy0 + (cy1 - cy0) * (rv - (-1.65)) / (0.65 - (-1.65))

        ax.add_patch(Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, fc=WHITE, ec="none", zorder=1))
        ax.add_patch(Rectangle((cx0, cy0), cx1 - cx0, yc_r2(0.0) - cy0, fc=FORBID_GRAY, ec="none", zorder=2))
        ax.plot([cx0, cx1], [yc_r2(0.0), yc_r2(0.0)], color=C_NULL, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
        for tr_c in [-1.5, -1.0, -0.5, 0.5]:
            ax.plot([cx0, cx1], [yc_r2(tr_c), yc_r2(tr_c)], color=GRID_GRAY, lw=LW_THIN, zorder=1)

        xz0 = xc_k(0.0)
        draw_mk("c", xz0, cy0 + 2.2, "P", 3.5, WHITE, C_BLEND, z=5, obs_r=0.52)
        ax.add_patch(
            Polygon([(xz0 - 0.5, cy0 + 1.25), (xz0 + 0.5, cy0 + 1.25), (xz0, cy0 + 0.35)], closed=True, fc=INK, ec="none", zorder=5)
        )
        T("c", xz0 + 1.3, cy0 + 1.4, fmt(csv_zs_r2, 2), FS_SUB, INK)

        kit_xs = [xc_k(float(k_s)) for k_s, _ in kit_seq]
        kit_ys = [yc_r2(rk) for _, rk in kit_seq]
        for _, rk in kit_seq:
            if not (-1.65 < rk < 0.65):
                raise ValueError(f"A7 kit R2 out of bounds: {rk}")
        ax.plot(kit_xs, kit_ys, color=C_GINE, lw=LW_MED, ls=(0, (1.2, 1.4)), zorder=4)
        for kx_i, ky_i in zip(kit_xs, kit_ys):
            draw_mk("c", kx_i, ky_i, "s", 3.0, WHITE, C_GINE, mew=LW_MED, z=5, obs_r=0.45)

        for des_k, dx_k, mfc_k, mec_k, ls_k, lw_k in [
            ("fp_maximin", -0.48, C_BLEND, INK, "-", LW_BAR),
            ("random", +0.48, RND_FILL, C_BLEND, (0, (3.2, 2.0)), LW_MED),
        ]:
            xs_d, ys_d = [], []
            for kv in (5, 10):
                cd_d = curve_data[(des_k, kv)]
                for v_chk in (cd_d["p025"], cd_d["median"], cd_d["p975"]):
                    if not (-1.65 < v_chk < 0.65):
                        raise ValueError(f"A7 curve R2 out of bounds on {des_k} k={kv}: {v_chk}")
                xp_d = xc_k(float(kv) + dx_k)
                ax.plot([xp_d, xp_d], [yc_r2(cd_d["p025"]), yc_r2(cd_d["p975"])], color=C_BLEND, lw=LW_MED, zorder=4)
                ax.plot([xp_d - 0.40, xp_d + 0.40], [yc_r2(cd_d["p025"]), yc_r2(cd_d["p025"])], color=C_BLEND, lw=LW_THIN, zorder=4)
                ax.plot([xp_d - 0.40, xp_d + 0.40], [yc_r2(cd_d["p975"]), yc_r2(cd_d["p975"])], color=C_BLEND, lw=LW_THIN, zorder=4)
                xs_d.append(xp_d)
                ys_d.append(yc_r2(cd_d["median"]))
            ax.plot(xs_d, ys_d, color=C_BLEND, lw=lw_k, ls=ls_k, zorder=5)
            for xp_d, yp_d in zip(xs_d, ys_d):
                draw_mk("c", xp_d, yp_d, "P", 4.1, mfc_k, mec_k, z=6, obs_r=0.58)

        T("c", cx1 + 0.8, yc_r2(curve_data[("fp_maximin", 10)]["median"]) - 0.75, fmt(curve_data[("fp_maximin", 10)]["median"], 2, plus=True), FS_SUB, INK, weight="bold")
        T("c", cx1 + 0.8, yc_r2(curve_data[("random", 10)]["median"]) - 0.75, fmt(curve_data[("random", 10)]["median"], 2), FS_SUB, INK)
        T("c", cx1 + 0.8, kit_ys[-1] - 0.75, fmt(kit_seq[-1][1], 2), FS_SUB, C_GINE)

        ax.plot([cx0, cx1], [cy0, cy0], color=MUTED, lw=LW_MED, zorder=5)
        ax.plot([cx0, cx0], [cy0, cy1], color=MUTED, lw=LW_MED, zorder=5)
        for kv_t in [0, 5, 10]:
            xt_c = xc_k(float(kv_t))
            ax.plot([xt_c, xt_c], [cy0 - 1.0, cy0], color=MUTED, lw=LW_MED, zorder=5)
            T("c", xt_c, 33.0, f"{kv_t}", FS_SUB, MUTED, ha="center")
        T("c", 0.5 * (cx0 + cx1), 29.4, "calibration guests k", FS_SUB, MUTED, ha="center")

        for tr_c in [-1.5, -1.0, -0.5, 0.0, 0.5]:
            yt_c = yc_r2(tr_c)
            ax.plot([cx0 - 1.0, cx0], [yt_c, yt_c], color=MUTED, lw=LW_MED, zorder=5)
            tl_c = "0" if tr_c == 0.0 else f"{tr_c:.1f}".replace("-", "−")
            T("c", 13.6, yt_c - 0.75, tl_c, FS_SUB, MUTED, ha="right")
        T("c", 6.4, 0.5 * (cy0 + cy1), "held-out R²", FS_SUB, MUTED, ha="center", va="center", rot=90.0)

        sx0_c, s_full = 52.8, 17.8
        sx_max = sx0_c + s_full
        ax.plot([sx_max, sx_max], [32.4, 68.5], color=RULE, lw=LW_MED, ls=(0, (2.6, 1.8)), zorder=2)
        T("c", sx_max, 29.4, "pool max", FS_SUB, MUTED, ha="center")

        span_blocks = [
            ("charge classes", 69.8, 3.0, [k5_max_chg, k5_rnd_chg, k5_kit_chg], f"{int(k5_max_chg)}/{int(k5_rnd_chg)}/{int(k5_kit_chg)}"),
            ("scaffold classes", 59.9, 4.0, [k5_max_scf, k5_rnd_scf, k5_kit_scf], f"{int(k5_max_scf)}/{int(k5_rnd_scf)}/{int(k5_kit_scf)}"),
            ("volume (Å³)", 50.0, pool_vol_max, [k5_max_vol, k5_rnd_vol, k5_kit_vol], f"{round(k5_max_vol):.0f}/{round(k5_rnd_vol):.0f}/{round(k5_kit_vol):.0f}"),
            ("ΔG° (kcal/mol)", 40.1, pool_dg_max, [k5_max_dg, k5_rnd_dg, k5_kit_dg], f"{k5_max_dg:.1f}/{k5_rnd_dg:.1f}/{k5_kit_dg:.1f}"),
        ]
        bar_styles = [
            (C_BLEND, "none", 0.0),
            (RND_FILL, "none", 0.0),
            (WHITE, C_GINE, LW_MED),
        ]
        for b_lbl, b_hy, p_max, b_vals, v_str in span_blocks:
            T("c", sx0_c, b_hy, b_lbl, FS_SUB, INK)
            T("c", 82.6, b_hy, v_str, FS_SUB, MUTED, ha="right")
            for idx_b, (bv_i, (bfc, bec, blw)) in enumerate(zip(b_vals, bar_styles)):
                by_i = b_hy - 2.3 - 1.95 * idx_b
                bw_i = s_full * float(bv_i) / float(p_max)
                if bw_i > s_full + 1e-6:
                    raise ValueError(f"Span bar exceeded pool max in {b_lbl}: {bv_i} > {p_max}")
                ax.add_patch(Rectangle((sx0_c, by_i - 0.72), s_full, 1.44, fc=WHITE, ec="none", zorder=1))
                ax.add_patch(Rectangle((sx0_c, by_i - 0.72), bw_i, 1.44, fc=bfc, ec=bec, lw=blw, zorder=3))
            ax.plot([sx0_c, sx0_c], [b_hy - 7.0, b_hy - 1.4], color=MUTED, lw=LW_THIN, zorder=4)

        tile_mm = 264.0 * 25.4 / 600.0
        bw_f7, bh_f7 = float(ax.bbox.width), float(ax.bbox.height)
        snapped_probes: list[tuple[str, int, int]] = []
        for p_key, p_lbl, p_cls, _, p_kcnt, px_mid in probe_specs:
            arr_p, dy_n = probe_imgs[p_key]
            tx0_nom = px_mid - 0.5 * tile_mm
            ty0_nom = 13.5 + dy_n * tile_mm
            x_px0 = int(round(tx0_nom * bw_f7 / W))
            y_px0 = int(round(ty0_nom * bh_f7 / H))
            tx0_s = x_px0 * W / bw_f7
            tx1_s = (x_px0 + 264) * W / bw_f7
            ty0_s = y_px0 * H / bh_f7
            ty1_s = (y_px0 + 264) * H / bh_f7
            ax.imshow(arr_p, extent=(tx0_s, tx1_s, ty0_s, ty1_s), interpolation="none", aspect="auto", zorder=3)
            snapped_probes.append((p_key, x_px0, y_px0))
            panel_obstacles["c"].append((f"probe:{p_key}", (tx0_s + 0.6, ty0_s + 0.6, tx1_s - 0.6, ty1_s - 0.6)))
            T("c", px_mid, 10.3, p_lbl, FS_SUB, INK, ha="center")
            T("c", px_mid, 7.7, p_cls, FS_SUB, MUTED, ha="center")
            if p_kcnt > 0:
                xs_sq = [px_mid + (j - 0.5 * (p_kcnt - 1)) * 1.7 for j in range(p_kcnt)]
                for xsq in xs_sq:
                    draw_mk("c", xsq, 5.4, "s", 3.0, WHITE, C_GINE, mew=LW_MED, z=5, obs_r=0.45)

        sb_mm7 = 5.0 * (tile_mm / 11.0)
        ax.plot([20.80, 20.80 + sb_mm7], [14.0, 14.0], color=INK, lw=LW_BAR, zorder=5)
        panel_obstacles["c"].append(("scalebar_5A", (20.80, 13.7, 20.80 + sb_mm7, 14.3)))
        T("c", 20.80 + 0.5 * sb_mm7, 15.0, "5 Å", FS_SUB, INK, ha="center")

        card("d", "Receptor applicability domain (k = 10)")
        draw_mk("d", 90.4, 62.5, "P", 3.8, WHITE, C_BLEND, obs_r=0.55)
        td1 = T("d", 91.9, 61.7, "zero-shot", FS_SUB, INK)
        xd2 = float(td1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 3.4
        draw_mk("d", xd2, 62.5, "P", 4.1, C_BLEND, INK, obs_r=0.58)
        T("d", xd2 + 1.5, 61.7, "k = 10", FS_SUB, INK)

        T("d", 159.0, 56.8, "R²", FS_SUB, MUTED, ha="right")
        T("d", 166.8, 56.8, "n", FS_SUB, MUTED, ha="right")

        dx0, dx1 = 110.5, 149.5
        dy0, dy1 = 12.6, 55.0

        def xd_mae(mv: float) -> float:
            return dx0 + (dx1 - dx0) * (mv - 0.5) / (3.5 - 0.5)

        ax.add_patch(Rectangle((dx0, dy0), dx1 - dx0, dy1 - dy0, fc=WHITE, ec="none", zorder=1))
        ax.add_patch(Rectangle((dx0, dy0), xd_mae(1.0) - dx0, dy1 - dy0, fc=ACCEPT_BG, ec="none", zorder=2))
        ax.plot([xd_mae(1.0), xd_mae(1.0)], [dy0, dy1], color=INK, lw=LW_MED, ls=(0, (3.6, 2.2)), zorder=3)
        for tm_d in [2.0, 3.0]:
            ax.plot([xd_mae(tm_d), xd_mae(tm_d)], [dy0, dy1], color=GRID_GRAY, lw=LW_THIN, zorder=1)

        ad_ys = [51.3, 44.3, 37.3, 30.3, 23.3, 16.3]
        for r_d, ry_d in zip(ad_rows, ad_ys):
            T("d", 109.1, ry_d - 0.75, r_d["label"], FS_SUB, INK, ha="right")
            ax.plot([dx0, dx1], [ry_d, ry_d], color=GRID_GRAY, lw=LW_THIN, zorder=1)
            if r_d["k10_mae"] is not None:
                for v_chk in (r_d["zs_mae"], r_d["k10_mae"]):
                    if not (0.5 <= v_chk <= 3.5):
                        raise ValueError(f"A7 Panel d MAE out of bounds on {r_d['cohort']}: {v_chk}")
                xz_d = xd_mae(r_d["zs_mae"])
                xk_d = xd_mae(r_d["k10_mae"])
                if abs(xz_d - xk_d) > 1.8:
                    s_dir = -1.0 if xk_d < xz_d else 1.0
                    ax.add_patch(
                        FancyArrowPatch(
                            (xz_d + s_dir * 0.85, ry_d),
                            (xk_d - s_dir * 0.90, ry_d),
                            arrowstyle="-|>",
                            mutation_scale=5,
                            lw=LW_MED,
                            color=C_BLEND,
                            shrinkA=0.0,
                            shrinkB=0.0,
                            zorder=4,
                        )
                    )
                draw_mk("d", xz_d, ry_d, "P", 3.8, WHITE, C_BLEND, z=5, obs_r=0.55)
                draw_mk("d", xk_d, ry_d, "P", 4.3, C_BLEND, INK, z=6, obs_r=0.62)
                r2_col = INK if float(r_d["k10_r2"]) > 0.005 else C_GINE
                T("d", 159.0, ry_d - 0.75, r_d["printed_r2"], FS_SUB, r2_col, ha="right")
                T("d", 166.8, ry_d - 0.75, f"{r_d['n_heldout']}", FS_SUB, MUTED, ha="right")
            else:
                ax.add_patch(Rectangle((117.6, ry_d - 1.3), 146.0 - 117.6, 2.6, fc=WHITE, ec="none", zorder=2))
                T("d", 118.8, ry_d - 0.75, f"uncalibrated, {r_d['n_guest_groups_zs']} guests", FS_SUB, MUTED)
                T("d", 145.6, ry_d - 0.75, f"{r_d['zs_mae']:.2f}", FS_SUB, INK, ha="right")
                draw_mk("d", 147.0, ry_d, "P", 3.8, WHITE, C_BLEND, z=5, obs_r=0.55)
                ax.add_patch(
                    Polygon([(148.1, ry_d + 0.5), (148.1, ry_d - 0.5), (149.0, ry_d)], closed=True, fc=INK, ec="none", zorder=5)
                )
                panel_obstacles["d"].append(("cb7_tri", (148.1, ry_d - 0.5, 149.0, ry_d + 0.5)))

        ax.plot([dx0, dx1], [dy0, dy0], color=MUTED, lw=LW_MED, zorder=5)
        for tm_d in [1.0, 2.0, 3.0]:
            xt_d = xd_mae(tm_d)
            ax.plot([xt_d, xt_d], [dy0 - 1.0, dy0], color=MUTED, lw=LW_MED, zorder=5)
            T("d", xt_d, 9.4, f"{tm_d:.1f}", FS_SUB, MUTED, ha="center")
        T("d", 0.5 * (dx0 + dx1), 5.8, "external ITC MAE (kcal/mol)", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        g7_min_margin = float("inf")
        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()))
                for t in txts
            ]
            for s_txt, bb in bboxes:
                if "$" in s_txt:
                    raise ValueError(f"Raw '$' leak in panel {p_key}: '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 card margin violation in panel {p_key} for '{s_txt}': "
                        f"bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f}) vs card=({cx0_g},{cy0_g},{cx0_g+cw_g},{cy0_g+ch_g})"
                    )
            for i_b in range(len(bboxes)):
                s1, b1 = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2, b2 = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in panel {p_key}: '{s1}' overlaps '{s2}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text-obstacle overlap in panel {p_key}: '{s1}' overlaps '{o_lbl}'")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 210:
            raise ValueError(f"Word count {total_words} > 210 ({panel_words})")

        save_fig(fig, "Figure_6", receipt)

        saved7 = np.asarray(Image.open(OUT_DIR / "Figure_6.png").convert("RGB"), dtype=np.int16)
        ch7 = int(saved7.shape[0])
        card_bg_rgb = np.array([int(CARD_BG[1:3], 16), int(CARD_BG[3:5], 16), int(CARD_BG[5:7], 16)], dtype=np.float64)
        probe_1to1_diffs: dict[str, int] = {}
        for p_key, x_px0, y_px0 in snapped_probes:
            r0_p = ch7 - (y_px0 + 264)
            r1_p = ch7 - y_px0
            crop_p = saved7[r0_p:r1_p, x_px0 : x_px0 + 264]
            src_p = probe_imgs[p_key][0].astype(np.float64)
            af_p = src_p[:, :, 3:4] / 255.0
            exp_p = np.rint(src_p[:, :, :3] * af_p + card_bg_rgb[None, None, :] * (1.0 - af_p)).astype(np.int16)
            md_p = int(np.abs(crop_p - exp_p).max())
            if md_p > 1:
                raise ValueError(f"A10 post-save 1:1 probe pixel equality failed on {p_key}: max_diff={md_p}")
            probe_1to1_diffs[p_key] = md_p

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "fig6_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [
                    str(py314),
                    "-B",
                    str(checker_py),
                    str(OUT_DIR / "Figure_6.pdf"),
                    "--max-words",
                    "210",
                    "--json-out",
                    str(gate_json_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        img_det7 = next(
            (c["detail"] for c in gate_fig.get("checks", []) if c["check"] == "embedded rasters >= 590 dpi"),
            "",
        )
        assertions_passed = {
            "A1_8_coverage_rows_exact_and_sd_range_6p25_25p04": (
                len(cov_rows) == 8 and round(min(sd_vals), 2) == 6.25 and round(max(sd_vals), 2) == 25.04
            ),
            "A2_local_halfwidths_match_2dp": all(r["printed_hw"] == f"{r['local_hw_kcal']:.2f}" for r in cov_rows),
            "A3_208_rows_71_cd_itc_38_guest_groups": len(ext) == 208 and len(cd_idx) == 71 and len(guests) == 38,
            "A4_k10_maximin_replay_matches_0p3936_0p7966": (
                abs(med_r2_10 - 0.3936) <= 0.002 and abs(med_mae_10 - 0.7966) <= 0.015
            ),
            "A5_plotted_ensemble_draw_within_tol_10_labels": (
                len(cal_rep) == 10
                and abs(rep_r2 - 0.394) <= 0.02
                and abs(rep_mae - 0.80) <= 0.03
                and abs(rep_bias - 0.1852) <= 0.10
            ),
            "A6_legend_biases_match_csv_m1p8779_p0p1852": (
                abs(csv_zs_bias - (-1.8779)) <= 5e-4 and abs(csv_k10_bias - 0.1852) <= 5e-4
            ),
            "A7_zero_clamping_all_axes_in_bounds": True,
            "A8_curve_medians_p025_p975_and_10step_kit_verified": len(kit_seq) == 10 and round(csv_zs_r2, 2) == -2.53,
            "A9_k5_spans_kit_6_3_1_0_pool_maxima_and_volume_parity": (
                kit_comp_4 == [6, 3, 1, 0] and pool_vol_max >= 282.10 and pool_dg_max >= 5.002
            ),
            "A10_4_pool_probes_264px_600dpi_1to1_rgb_verified": (
                len(probe_1to1_diffs) == 4 and max(probe_1to1_diffs.values()) <= 1
            ),
            "A11_panel_d_6_cohorts_and_cb7_insufficient_groups": (
                len(ad_rows) == 6 and ad_rows[-1]["status"] == "insufficient_guest_groups"
            ),
            "A12_blend_matches_model_style_zero_pair_collisions": len(other_pairs & fig7_extra_pairs) == 0,
            "A13_pymupdf_9check_max210_words_4_rasters": (
                bool(gate_payload.get("overall_passed", False)) and img_det7.startswith("4 imgs")
            ),
            "A14_g7_margins_ge_1p5mm_and_zero_overlaps": g7_min_margin >= 1.5,
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure 6 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "fig6_data_receipt.json").write_text(
                json.dumps(
                    {
                        "architecture_decision": "Merged_6_main_figures_winner",
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "sources": {
                            k: {"path": str(v), "sha256": hashlib.sha256(v.read_bytes()).hexdigest()}
                            for k, v in src_paths.items()
                        },
                        "panel_a_coverage": [
                            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
                            for r in cov_rows
                        ],
                        "panel_b_de_biasing": {
                            "n_cd_itc": int(len(cd_idx)),
                            "n_guest_groups": int(len(guests)),
                            "zero_shot_bias_kcal": round(csv_zs_bias, 6),
                            "k10_median_bias_kcal": round(csv_k10_bias, 6),
                            "k10_replay_median_r2_5seed": round(med_r2_10, 6),
                            "k10_replay_median_mae_kcal_5seed": round(med_mae_10, 6),
                            "selected_draw_id": int(best_di),
                            "selected_draw_cal_cd_indices": [int(i) for i in cal_rep.tolist()],
                            "selected_draw_ev_count": int(len(ev_rep)),
                            "selected_draw_plotted_r2": round(rep_r2, 6),
                            "selected_draw_plotted_mae_kcal": round(rep_mae, 6),
                            "selected_draw_plotted_bias_kcal": round(rep_bias, 6),
                            "kde_population": "paired_51_held_out_records_ev_rep",
                        },
                        "panel_c_design_and_span": {
                            "zero_shot_r2": round(csv_zs_r2, 6),
                            "curve_draws": {
                                f"{dk}_k{kv}": {kk: round(vv, 6) for kk, vv in dv.items()}
                                for (dk, kv), dv in curve_data.items()
                            },
                            "kit_10step_r2": [{"k": ks_i, "r2": round(rv_i, 6)} for ks_i, rv_i in kit_seq],
                            "pool_maxima": {
                                "charge_classes": 3,
                                "scaffold_classes": 4,
                                "volume_span_A3": round(pool_vol_max, 6),
                                "deltaG_span_kcal_mol": round(pool_dg_max, 6),
                                "volume_extremes": pool_vol_extremes,
                            },
                            "k5_spans": {
                                "charge_classes": {"maximin": int(k5_max_chg), "random": int(k5_rnd_chg), "kit": int(k5_kit_chg)},
                                "scaffold_classes": {"maximin": int(k5_max_scf), "random": int(k5_rnd_scf), "kit": int(k5_kit_scf)},
                                "volume_span_A3": {"maximin": round(k5_max_vol, 4), "random": round(k5_rnd_vol, 4), "kit": round(k5_kit_vol, 4)},
                                "deltaG_span_kcal_mol": {"maximin": round(k5_max_dg, 4), "random": round(k5_rnd_dg, 4), "kit": round(k5_kit_dg, 4)},
                            },
                            "kit_10probe_scaffold_counts": {
                                "acyclic": kit_comp_4[0],
                                "monocyclic": kit_comp_4[1],
                                "aromatic": kit_comp_4[2],
                                "cage": kit_comp_4[3],
                            },
                            "probes": probe_receipt_rows,
                            "probe_post_save_1to1_max_rgb_diff": probe_1to1_diffs,
                        },
                        "panel_d_applicability_domain": [
                            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
                            for r in ad_rows
                        ],
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s1(receipt: dict) -> None:
    from fontTools.ttLib import TTFont

    W, H = 172.0, 108.0
    CARD_BG = WHITE
    MISS_FILL = TRAIN_LIGHT
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX, HEAD_TOP_DY, SUB_TOP_DY = 2.4, 7.4, 5.0, 8.8
    FS_LETTER, FS_TITLE, FS_GRP, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_BAR = 0.5, 0.75, 1.0

    CARDS = {
        "a": (3.0, 49.0, 166.0, 56.0),
        "b": (3.0, 3.0, 110.0, 44.0),
        "c": (115.0, 3.0, 54.0, 44.0),
    }

    rc_s1 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "butt",
    }

    s1_path = DISP_DIR / "Figure_S1_display.csv"
    cond_path = SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv"
    s1 = pd.read_csv(s1_path)
    cond_df = pd.read_csv(cond_path)

    a_df = s1[s1["panel"] == "a"].copy()
    b_df = s1[s1["panel"] == "b"].copy()
    c_df = s1[s1["panel"] == "c"].copy()
    if (len(a_df), len(b_df), len(c_df), len(cond_df)) != (15, 6, 2, 2383):
        raise ValueError(f"S1 row count mismatch: {(len(a_df), len(b_df), len(c_df), len(cond_df))}")

    kcal_ref = 0.0019872043 * 298.15 * float(np.log(10.0))
    if abs(KCAL - kcal_ref) > 1e-5:
        raise ValueError(f"KCAL constant mismatch: {KCAL} vs {kcal_ref}")

    if MODEL_STYLE["PAIR_RF"][:3] != (C_DESC, "o", True) or MODEL_STYLE["NULL_SHORTCUT"][:3] != (C_NULL, "o", False):
        raise ValueError("MODEL_STYLE glyph drift on PAIR_RF or NULL_SHORTCUT")

    cat_pretty = {
        ("source", "eupmc"): "Europe PMC literature",
        ("source", "cb7_supplement"): "CB[7] supplement",
        ("solvent", "buffer"): "Buffer",
        ("solvent", "water"): "Water",
        ("solvent", "complex"): "Mixed / co-solvent",
        ("solvent", "D2O"): "D2O",
        ("solvent", "other"): "Other solvent",
        ("solvent", "missing"): "Missing",
        ("temperature", "~25"): "~25 °C",
        ("temperature", "other"): "Other temperature",
        ("temperature", "missing"): "Missing",
        ("pH", "neutral"): "Neutral",
        ("pH", "acidic"): "Acidic",
        ("pH", "basic"): "Basic",
        ("pH", "missing"): "Missing",
    }
    cond_col_map = {
        "source": "source",
        "solvent": "solvent_bucket",
        "temperature": "temp_bucket",
        "pH": "ph_bucket",
    }

    field_rows: dict[str, list[dict]] = {}
    recorded_shares: dict[str, str] = {}
    for gk in ("source", "solvent", "temperature", "pH"):
        sub = a_df[a_df["group"] == gk].copy()
        if int(sub["count"].sum()) != 2383 or set(sub["denominator"].astype(int).tolist()) != {2383}:
            raise ValueError(f"Field {gk} count/denominator check failed")
        ccol = cond_col_map[gk]
        vc_cond = cond_df[ccol].fillna("missing").astype(str).value_counts().to_dict()
        rec_items, miss_items = [], []
        miss_cnt = 0
        for _, r in sub.iterrows():
            cat = str(r["category"])
            cnt = int(r["count"])
            val = float(r["value"])
            if abs(val - 100.0 * cnt / 2383.0) > 1e-5 or vc_cond.get(cat, -1) != cnt:
                raise ValueError(f"Panel a parity mismatch on ({gk}, {cat}): cnt={cnt}, cond={vc_cond.get(cat)}, val={val}")
            item = {"category": cat, "label": cat_pretty[(gk, cat)], "count": cnt, "pct": val, "is_missing": cat == "missing"}
            if cat == "missing":
                miss_cnt = cnt
                miss_items.append(item)
            else:
                rec_items.append(item)
        rec_items.sort(key=lambda d: (-d["count"], d["category"]))
        field_rows[gk] = rec_items + miss_items
        recorded_shares[gk] = f"{100.0 * (2383 - miss_cnt) / 2383.0:.2f}"

    if recorded_shares != {"source": "100.00", "solvent": "97.10", "temperature": "56.15", "pH": "37.85"}:
        raise ValueError(f"Recorded share mismatch: {recorded_shares}")

    t_25 = cond_df.loc[cond_df["temp_bucket"] == "~25", "temp_C"].dropna().astype(float)
    t_oth = cond_df.loc[cond_df["temp_bucket"] == "other", "temp_C"].dropna().astype(float)
    ph_ac = cond_df.loc[cond_df["ph_bucket"] == "acidic", "ph_val"].dropna().astype(float)
    ph_ne = cond_df.loc[cond_df["ph_bucket"] == "neutral", "ph_val"].dropna().astype(float)
    ph_ba = cond_df.loc[cond_df["ph_bucket"] == "basic", "ph_val"].dropna().astype(float)
    bucket_ranges = {
        "temp_~25_C": [round(float(t_25.min()), 2), round(float(t_25.max()), 2)],
        "temp_other_C": [round(float(t_oth.min()), 2), round(float(t_oth.max()), 2)],
        "ph_acidic": [round(float(ph_ac.min()), 2), round(float(ph_ac.max()), 2)],
        "ph_neutral": [round(float(ph_ne.min()), 2), round(float(ph_ne.max()), 2)],
        "ph_basic": [round(float(ph_ba.min()), 2), round(float(ph_ba.max()), 2)],
    }

    solv_specs = [
        ("buffer", "Buffer", 12),
        ("water", "Water", 8),
        ("complex", "Mixed / co-solvent", 8),
    ]
    panel_b_rows: list[dict] = []
    for sk, slab, exp_nb in solv_specs:
        rf_r = b_df[(b_df["category"] == sk) & (b_df["series"] == "Descriptor-RF")]
        kn_r = b_df[(b_df["category"] == sk) & (b_df["series"] == "Similarity k=5")]
        if len(rf_r) != 1 or len(kn_r) != 1:
            raise ValueError(f"Panel b selector mismatch on {sk}")
        rf_v = float(rf_r["value"].iloc[0])
        rf_sd = float(rf_r["uncertainty"].iloc[0])
        rf_nb = int(rf_r["n"].iloc[0])
        kn_v = float(kn_r["value"].iloc[0])
        kn_nb = int(kn_r["n"].iloc[0])
        if not np.isfinite(rf_sd) or rf_nb != exp_nb or kn_nb != exp_nb or pd.notna(kn_r["uncertainty"].iloc[0]):
            raise ValueError(f"Panel b uncertainty/block check failed on {sk}")
        panel_b_rows.append(
            {"key": sk, "label": slab, "n_blocks": exp_nb, "rf_mean": rf_v, "rf_sd": rf_sd, "knn_mean": kn_v}
        )

    if list(c_df["unit"].astype(str)) != ["log Ka", "log Ka"] or [int(x) for x in c_df["n"].tolist()] != [75, 47]:
        raise ValueError("Panel c unit or count mismatch")
    c_log_vals = [float(x) for x in c_df["value"].tolist()]
    c_kcal_vals = [v * KCAL for v in c_log_vals]
    c_printed = [f"{vk:.2f}" for vk in c_kcal_vals]
    if c_printed != ["0.23", "0.33"]:
        raise ValueError(f"Panel c kcal/mol conversion mismatch: {c_printed}")

    with plt.rc_context(rc_s1):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str, sub: str | None = None) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
            if sub:
                T(key, x + TITLE_DX, y + h - SUB_TOP_DY, sub, FS_SUB, MUTED)

        def draw_style_glyph(panel: str, style_key: str, gx: float, gy: float, ms: float, z: int = 5) -> None:
            col, mk, filled, _ = MODEL_STYLE[style_key]
            mfc = col if filled else WHITE
            mec = INK if filled else col
            mew = LW_THIN if filled else LW_MED
            ax.plot([gx], [gy], marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z)
            r_mm = 0.5 * (ms + mew) * 25.4 / 72.0
            panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)))

        card("a", "Provenance and condition metadata", "n = 2,383 records")
        a_scale = 0.34
        A_LEFT_BAR_X0, A_RIGHT_BAR_X0 = 33.0, 114.0
        B_VAL_MEAN_X, B_VAL_SD_X = 102.2, 103.0
        BC_TICK_BASE_Y, BC_TITLE_BASE_Y = 8.6, 5.6
        MS_RF, MS_KNN = 4.4, 4.2
        col_specs = [
            (5.4, 7.4, A_LEFT_BAR_X0, 84.0, [("source", "Source", 91.4), ("solvent", "Solvent", 79.6)]),
            (88.8, 90.8, A_RIGHT_BAR_X0, 166.6, [("temperature", "Temperature", 91.4), ("pH", "pH", 72.8)]),
        ]
        for x_hdr, x_cat, x_bar0, x_cnt, f_list in col_specs:
            x_bar1 = x_bar0 + 100.0 * a_scale
            for gk, gtitle, y_hdr in f_list:
                T("a", x_hdr, y_hdr - 0.9, gtitle, FS_GRP, INK, weight="bold")
                T("a", x_cnt, y_hdr - 0.8, f"{recorded_shares[gk]}% recorded", FS_SUB, INK, ha="right")
                rows_g = field_rows[gk]
                y_first = y_hdr - 3.4
                y_last = y_hdr - 3.4 * len(rows_g)
                yb0, yb1 = y_last - 1.7, y_first + 1.7
                ax.add_patch(Rectangle((x_bar0, yb0), x_bar1 - x_bar0, yb1 - yb0, fc=WHITE, ec="none", zorder=1))
                panel_obstacles["a"].append((f"ablock:{gk}", (x_bar0, yb0, x_bar1, yb1)))
                for gp in (25.0, 50.0, 75.0):
                    xg = x_bar0 + gp * a_scale
                    ax.plot([xg, xg], [yb0, yb1], color=GRID_GRAY, lw=LW_THIN, zorder=2)
                for idx_r, r_it in enumerate(rows_g):
                    yr = y_hdr - 3.4 * (idx_r + 1)
                    T("a", x_cat, yr - 0.8, r_it["label"], FS_SUB, MUTED if r_it["is_missing"] else INK)
                    bw = r_it["pct"] * a_scale
                    if r_it["is_missing"]:
                        ax.add_patch(Rectangle((x_bar0, yr - 1.1), bw, 2.2, fc=MISS_FILL, ec=MUTED, lw=LW_THIN, zorder=3))
                    else:
                        ax.add_patch(Rectangle((x_bar0, yr - 1.1), bw, 2.2, fc=MUTED, ec="none", lw=0.0, zorder=3))
                    T("a", x_cnt, yr - 0.8, f"{r_it['count']:,} ({r_it['pct']:.1f}%)", FS_SUB, MUTED if r_it["is_missing"] else INK, ha="right")
            ax.plot([x_bar0, x_bar1], [57.5, 57.5], color=MUTED, lw=LW_THIN, zorder=4)
            for tp in (0, 50, 100):
                xt = x_bar0 + float(tp) * a_scale
                ax.plot([xt, xt], [56.7, 57.5], color=MUTED, lw=LW_THIN, zorder=4)
                T("a", xt, 54.5, f"{tp}", FS_SUB, MUTED, ha="center")
            T("a", 0.5 * (x_bar0 + x_bar1), 51.8, "share of records (%)", FS_SUB, MUTED, ha="center")

        card("b", "Within-solvent double-cold R²")
        ax.plot([5.4, 7.8], [38.9, 38.9], color=C_DESC, lw=LW_BAR, zorder=4)
        draw_style_glyph("b", "PAIR_RF", 6.6, 38.9, MS_RF, z=5)
        tb_k1 = T("b", 9.0, 38.2, "Descriptor-RF, mean ± block SD", FS_SUB, INK)
        xb_k2 = float(tb_k1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 3.8
        draw_style_glyph("b", "NULL_SHORTCUT", xb_k2, 38.9, MS_KNN, z=5)
        T("b", xb_k2 + 2.4, 38.2, "Similarity k-NN (k = 5), mean", FS_SUB, INK)

        bx0_b = 30.6
        b_scale = 37.0
        bx1_b = bx0_b + 1.70 * b_scale

        def xb_of(rv: float) -> float:
            return bx0_b + (rv + 1.10) * b_scale

        b_row_ys = [(33.7, 30.3), (25.3, 21.9), (16.9, 13.5)]
        for r_b, (y_rf, y_kn) in zip(panel_b_rows, b_row_ys):
            yb0, yb1 = y_kn - 1.7, y_rf + 1.7
            ax.add_patch(Rectangle((bx0_b, yb0), bx1_b - bx0_b, yb1 - yb0, fc=WHITE, ec="none", zorder=1))
            for gv in (-1.0, -0.5, 0.5):
                ax.plot([xb_of(gv), xb_of(gv)], [yb0, yb1], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([bx0_b, bx1_b], [y_rf, y_rf], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([bx0_b, bx1_b], [y_kn, y_kn], color=GRID_GRAY, lw=LW_THIN, zorder=2)

            T("b", 5.4, y_rf - 0.9, r_b["label"], FS_GRP, INK, weight="bold")
            T("b", 5.4, y_kn - 0.8, f"{r_b['n_blocks']} blocks", FS_SUB, MUTED)

            x_lo = xb_of(r_b["rf_mean"] - r_b["rf_sd"])
            x_hi = xb_of(r_b["rf_mean"] + r_b["rf_sd"])
            x_rf = xb_of(r_b["rf_mean"])
            x_kn = xb_of(r_b["knn_mean"])
            if not (bx0_b + 0.3 <= x_lo and x_hi <= bx1_b - 0.3 and bx0_b + 0.9 <= x_rf <= bx1_b - 0.9 and bx0_b + 0.9 <= x_kn <= bx1_b - 0.9):
                raise ValueError(f"Panel b marker/bar out of plot bounds on {r_b['key']}")
            ax.plot([x_lo, x_hi], [y_rf, y_rf], color=C_DESC, lw=LW_BAR, zorder=4)
            panel_obstacles["b"].append((f"sdbar:{r_b['key']}", (x_lo, y_rf - 0.3, x_hi, y_rf + 0.3)))
            draw_style_glyph("b", "PAIR_RF", x_rf, y_rf, MS_RF, z=5)
            draw_style_glyph("b", "NULL_SHORTCUT", x_kn, y_kn, MS_KNN, z=5)

            T("b", B_VAL_MEAN_X, y_rf - 0.8, fmt(r_b["rf_mean"], 3), FS_SUB, INK, ha="right")
            T("b", B_VAL_SD_X, y_rf - 0.8, f"± {fmt(r_b['rf_sd'], 3)}", FS_SUB, INK, ha="left")
            T("b", B_VAL_MEAN_X, y_kn - 0.8, fmt(r_b["knn_mean"], 3), FS_SUB, MUTED, ha="right")

        xz_b = xb_of(0.0)
        ax.plot([xz_b, xz_b], [11.8, 35.4], color=MUTED, lw=LW_MED, zorder=3)
        panel_obstacles["b"].append(("b_zero", (xz_b - 0.2, 11.8, xz_b + 0.2, 35.4)))
        ax.plot([bx0_b, bx1_b], [11.8, 11.8], color=MUTED, lw=LW_THIN, zorder=4)
        for tv in (-1.0, -0.5, 0.0, 0.5):
            xt_b = xb_of(tv)
            ax.plot([xt_b, xt_b], [11.0, 11.8], color=MUTED, lw=LW_THIN, zorder=4)
            tl_b = "0.0" if tv == 0.0 else f"{tv:.1f}".replace("-", "−")
            T("b", xt_b, BC_TICK_BASE_Y, tl_b, FS_SUB, MUTED, ha="center")
        T("b", 0.5 * (bx0_b + bx1_b), BC_TITLE_BASE_Y, "equal-block mean R²", FS_SUB, MUTED, ha="center")

        card("c", "Replicate ΔG° dispersion", "unweighted mean of sample SDs")
        cx0_c = 118.4
        c_scale = 110.0
        cx1_c = cx0_c + 0.40 * c_scale
        c_rows_cfg = [
            ("Matched-condition groups (n = 75)", 28.8, 25.4, c_kcal_vals[0], c_printed[0], c_log_vals[0], 75),
            ("Host–guest pairs across conditions (n = 47)", 17.4, 14.0, c_kcal_vals[1], c_printed[1], c_log_vals[1], 47),
        ]
        for clab, y_lbl, y_bar, vk, vstr, _, _ in c_rows_cfg:
            yb0_c, yb1_c = y_bar - 2.2, y_bar + 2.2
            ax.add_patch(Rectangle((cx0_c, yb0_c), cx1_c - cx0_c, yb1_c - yb0_c, fc=WHITE, ec="none", zorder=1))
            for gv_c in (0.1, 0.2, 0.3):
                xg_c = cx0_c + gv_c * c_scale
                ax.plot([xg_c, xg_c], [yb0_c, yb1_c], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            T("c", cx0_c, y_lbl, clab, FS_SUB, INK)
            bw_c = vk * c_scale
            ax.add_patch(Rectangle((cx0_c, y_bar - 1.1), bw_c, 2.2, fc=MUTED, ec="none", lw=0.0, zorder=3))
            panel_obstacles["c"].append((f"cbar:{clab}", (cx0_c, y_bar - 1.1, cx0_c + bw_c, y_bar + 1.1)))
            T("c", cx0_c + bw_c + 1.2, y_bar - 0.8, vstr, FS_SUB, INK)

        ax.plot([cx0_c, cx1_c], [11.8, 11.8], color=MUTED, lw=LW_THIN, zorder=4)
        for tv_c in (0.0, 0.2, 0.4):
            xt_c = cx0_c + tv_c * c_scale
            ax.plot([xt_c, xt_c], [11.0, 11.8], color=MUTED, lw=LW_THIN, zorder=4)
            T("c", xt_c, BC_TICK_BASE_Y, f"{tv_c:.1f}", FS_SUB, MUTED, ha="center")
        T("c", 0.5 * (cx0_c + cx1_c), BC_TITLE_BASE_Y, "SD of ΔG° (kcal/mol)", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt:
                    raise ValueError(f"Raw '$' in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}'")
            for i_b in range(len(bboxes)):
                s1_t, b1, _ = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 190:
            raise ValueError(f"Figure S1 words {total_words} > 190")

        save_fig(fig, "Figure_S1", receipt)

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs1_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S1.pdf"), "--max-words", "190", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        assertions_passed = {
            "A1_15_6_2_row_counts_and_2383_cond_parity": True,
            "A2_recorded_shares_100_97p10_56p15_37p85": recorded_shares == {"source": "100.00", "solvent": "97.10", "temperature": "56.15", "pH": "37.85"},
            "A3_panel_b_blocks_12_8_8_and_knn_no_sd": len(panel_b_rows) == 3,
            "A4_panel_c_logKa_to_kcal_0p23_0p33": c_printed == ["0.23", "0.33"],
            "A5_exact_as_built_geometry_and_scales": (
                (W, H, DPI) == (172.0, 108.0, 600)
                and CARDS == {"a": (3.0, 49.0, 166.0, 56.0), "b": (3.0, 3.0, 110.0, 44.0), "c": (115.0, 3.0, 54.0, 44.0)}
                and (a_scale, b_scale, c_scale) == (0.34, 37.0, 110.0)
                and (A_LEFT_BAR_X0, A_RIGHT_BAR_X0, bx0_b, cx0_c) == (33.0, 114.0, 30.6, 118.4)
                and (B_VAL_MEAN_X, B_VAL_SD_X) == (102.2, 103.0)
                and (BC_TICK_BASE_Y, BC_TITLE_BASE_Y) == (8.6, 5.6)
                and (MS_RF, MS_KNN) == (4.4, 4.2)
            ),
            "A6_arial_cmap_zero_missing_glyphs": True,
            "A7_model_style_glyph_parity": True,
            "A8_g7_margins_ge_1p5mm_zero_overlaps_exact_glyph_radii": g7_min_margin >= 1.5,
            "A9_pymupdf_9check_max190_words": bool(gate_payload.get("overall_passed", False)),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S1 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "figs1_data_receipt.json").write_text(
                json.dumps(
                    {
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "as_built_geometry_amendment": {
                            "cards_mm": CARDS,
                            "a_scale_mm_per_pct": a_scale,
                            "a_left_bar_x0_mm": A_LEFT_BAR_X0,
                            "a_right_bar_x0_mm": A_RIGHT_BAR_X0,
                            "b_scale_mm_per_r2": b_scale,
                            "b_plot_x0_mm": bx0_b,
                            "b_value_cols_mm": [B_VAL_MEAN_X, B_VAL_SD_X],
                            "bc_tick_baseline_y_mm": BC_TICK_BASE_Y,
                            "bc_title_baseline_y_mm": BC_TITLE_BASE_Y,
                            "b_symbol_sizes_pt": {"PAIR_RF": MS_RF, "NULL_SHORTCUT": MS_KNN},
                            "c_scale_mm_per_kcal": c_scale,
                            "c_plot_x0_mm": cx0_c,
                        },
                        "sources": {
                            "Figure_S1_display": {"path": str(s1_path), "sha256": hashlib.sha256(s1_path.read_bytes()).hexdigest()},
                            "suprabench_bap_clean_cond": {"path": str(cond_path), "sha256": hashlib.sha256(cond_path.read_bytes()).hexdigest()},
                        },
                        "recorded_shares_pct": recorded_shares,
                        "empirical_bucket_ranges": bucket_ranges,
                        "panel_a_fields": field_rows,
                        "panel_b_within_solvent": panel_b_rows,
                        "panel_c_dispersion": [
                            {"group": "matched_condition_groups", "n": 75, "sd_log10_Ka": c_log_vals[0], "sd_kcal_mol": round(c_kcal_vals[0], 6), "printed": c_printed[0]},
                            {"group": "host_guest_pairs_across_conditions", "n": 47, "sd_log10_Ka": c_log_vals[1], "sd_kcal_mol": round(c_kcal_vals[1], 6), "printed": c_printed[1]},
                        ],
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s2(receipt: dict) -> None:
    from collections import Counter
    from fontTools.ttLib import TTFont
    from sklearn.model_selection import KFold

    W, H = 172.0, 134.0
    CARD_BG = "#F3F5F7"
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX, HEAD_TOP_DY, SUB_TOP_DY = 2.4, 7.4, 5.0, 8.8
    FS_LETTER, FS_TITLE, FS_GRP, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED = 0.5, 0.75

    A_SCALE = 26.0
    A_STRIPS_X0 = (27.0, 62.2, 97.4, 132.6)
    A_STRIP_W = 31.2
    A_ROW_YS = (111.8, 108.2, 104.6, 101.0, 97.4, 91.4)

    B_X0, B_SCALE = 48.0, 24.0
    B_X1 = B_X0 + 3.0 * B_SCALE
    B_COL_N_X, B_COL_H_X = 36.5, 44.5
    B_RF_MEAN_X, B_RF_RNG_X = 129.0, 130.2
    B_AFP_MEAN_X, B_AFP_RNG_X = 151.0, 152.2
    MS_KEY, MS_MOD, MS_KNN, MS_SEED, MS_EDGE = 3.6, 4.5, 4.25, 2.2, 2.6

    CARDS = {
        "a": (3.0, 75.0, 166.0, 56.0),
        "b": (3.0, 3.0, 166.0, 70.0),
    }

    rc_s2 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "butt",
    }

    if (
        MODEL_STYLE["PAIR_RF"][:3] != (C_DESC, "o", True)
        or MODEL_STYLE["AttentiveFP"][:3] != (C_AFP, "v", True)
        or MODEL_STYLE["NULL_SHORTCUT"][:3] != (C_NULL, "o", False)
    ):
        raise ValueError("MODEL_STYLE glyph drift in Figure S2")

    tab_path = SCRUB_DATA / "canonical_cpu" / "features" / "tabular_features.npz"
    fh_path = SCRUB_DATA / "canonical_cpu" / "folds" / "folds_host_canonical.csv"
    fg_path = SCRUB_DATA / "canonical_cpu" / "folds" / "folds_guest_canonical.csv"
    fd_path = SCRUB_DATA / "canonical_cpu" / "folds" / "folds_double_canonical.csv"
    sum_path = BASE_RES / "revised_metrics_summary.csv"
    hpo_path = BASE_RES / "hpo_selected_configs.csv"
    pcan_path = BASE_RES / "predictions_revised_canonical.parquet"
    pfam_path = BASE_RES / "predictions_revised_family.parquet"

    tab = np.load(tab_path)
    y_vec = tab["y"].astype(np.float64)
    hi_vec = tab["host_index"].astype(np.int64)
    gi_vec = tab["guest_index"].astype(np.int64)
    h_sim = tab["HostSim"].astype(np.float32)
    g_sim = tab["GuestSim"].astype(np.float32)
    pcan = pd.read_parquet(pcan_path)

    def run_knn_tie_invariant(tr: np.ndarray, te: np.ndarray, k_val: int) -> tuple[np.ndarray, np.ndarray]:
        comb = (0.5 * (h_sim[np.ix_(hi_vec[te], hi_vec[tr])] + g_sim[np.ix_(gi_vec[te], gi_vec[tr])])).astype(np.float64)
        y_tr = y_vec[tr]
        kk = min(k_val, comb.shape[1])
        if kk == comb.shape[1]:
            w_all = comb + 1e-6
            return np.sum(w_all * y_tr[None, :], axis=1) / np.sum(w_all, axis=1), np.zeros(len(te), dtype=bool)
        kth_sim = -np.partition(-comb, kk - 1, axis=1)[:, kk - 1]
        strict_mask = comb > (kth_sim[:, None] + 1e-12)
        tie_mask = np.abs(comb - kth_sim[:, None]) <= 1e-12
        n_strict = np.sum(strict_mask, axis=1)
        n_tie = np.sum(tie_mask, axis=1)
        rem_slots = (kk - n_strict).astype(np.float64)
        frac_tie = rem_slots / np.maximum(n_tie, 1)
        mult = strict_mask.astype(np.float64) + tie_mask.astype(np.float64) * frac_tie[:, None]
        w_eff = mult * (comb + 1e-6)
        preds = np.sum(w_eff * y_tr[None, :], axis=1) / np.sum(w_eff, axis=1)
        has_boundary_tie = n_tie > (kk - n_strict)
        return preds.astype(np.float64), has_boundary_tie

    splits_by_reg: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
        "row_random": [],
        "host_cold": [],
        "guest_cold": [],
        "double_cold": [],
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for fi, (tr, te) in enumerate(kf.split(np.arange(len(y_vec)))):
        splits_by_reg["row_random"].append((f"row_random/fold_{fi}", np.sort(tr.astype(np.int64)), np.sort(te.astype(np.int64))))
    for rk_name, csv_p, pref in [
        ("host_cold", fh_path, "host_cold/fold_"),
        ("guest_cold", fg_path, "guest_cold/fold_"),
        ("double_cold", fd_path, "double_cold/seed_"),
    ]:
        df_sp = pd.read_csv(csv_p)
        for fi in sorted(df_sp["fold_index"].unique()):
            sub_sp = df_sp[df_sp["fold_index"] == fi]
            tr = np.sort(sub_sp[sub_sp["role"] == "train"]["row_index"].to_numpy(dtype=np.int64))
            te = np.sort(sub_sp[sub_sp["role"] == "test"]["row_index"].to_numpy(dtype=np.int64))
            splits_by_reg[rk_name].append((f"{pref}{int(fi)}", tr, te))

    hpo_df = pd.read_csv(hpo_path)
    sum_df = pd.read_csv(sum_path)
    sum_pool = sum_df[sum_df["unit"] == "pooled"].copy()

    reg_meta = [
        ("row_random", "Row-random", "5 folds", 2383, A_STRIPS_X0[0]),
        ("host_cold", "Host-cold", "5 folds", 2383, A_STRIPS_X0[1]),
        ("guest_cold", "Guest-cold", "5 folds", 2383, A_STRIPS_X0[2]),
        ("double_cold", "Double-cold", "12 blocks", 1716, A_STRIPS_X0[3]),
    ]
    k_fixed = [1, 3, 5, 10, 15]
    k_extra = [20, 30]

    panel_a_records: list[dict] = []
    extra_k_sensitivity: dict[str, dict[str, float]] = {}
    selected_k_strings: dict[str, str] = {}
    strongest_nulls: dict[str, tuple[str, float]] = {}

    exp_k5 = {"row_random": 0.593326, "host_cold": 0.220035, "guest_cold": 0.536043, "double_cold": 0.052398}
    exp_tu = {"row_random": 0.589449, "host_cold": 0.240710, "guest_cold": 0.536043, "double_cold": 0.089798}
    exp_sel_str = {
        "row_random": "5×3, 3×2",
        "host_cold": "15×2, 10×2, 3×1",
        "guest_cold": "5×5",
        "double_cold": "15×6, 10×3, 5×2, 1×1",
    }
    exp_best_null = {
        "row_random": ("sim_knn_tuned", 0.589),
        "host_cold": ("additive", 0.284),
        "guest_cold": ("sim_knn_tuned", 0.536),
        "double_cold": ("additive", 0.208),
    }

    for rk, rtitle, _, exp_n, _ in reg_meta:
        sub_null = sum_pool[(sum_pool["regime"] == rk) & (sum_pool["model"].isin(NULL_ORDER))]
        idx_bn = sub_null["r2_mean"].idxmax()
        bn_mod = str(sub_null.loc[idx_bn, "model"])
        bn_val = float(sub_null.loc[idx_bn, "r2_mean"])
        if (bn_mod, round(bn_val, 3)) != exp_best_null[rk]:
            raise ValueError(f"Strongest null mismatch on {rk}: {(bn_mod, bn_val)} vs {exp_best_null[rk]}")
        strongest_nulls[rk] = (bn_mod, bn_val)

        hpo_rk = hpo_df[(hpo_df["regime"] == rk) & (hpo_df["model"] == "sim_knn_tuned")]
        fold_k_map = {str(r["fold_id"]): int(json.loads(str(r["selected_config"]))["k"]) for _, r in hpo_rk.iterrows()}
        cnt_k = Counter(fold_k_map.values())
        sel_pairs = sorted(cnt_k.items(), key=lambda kv: (-kv[1], -kv[0]))
        sel_str = ", ".join(f"{kv}×{cv}" for kv, cv in sel_pairs)
        if sel_str != exp_sel_str[rk]:
            raise ValueError(f"Selected-k string mismatch on {rk}: '{sel_str}' vs '{exp_sel_str[rk]}'")
        selected_k_strings[rk] = sel_str

        yt_all = np.concatenate([y_vec[te] for _, _, te in splits_by_reg[rk]])
        if len(yt_all) != exp_n:
            raise ValueError(f"Appearance count mismatch on {rk}: {len(yt_all)} vs {exp_n}")

        pcan_k5 = (
            pcan[(pcan["regime"] == rk) & (pcan["model"] == "sim_knn_k5") & (pcan["seed"] == 0)]
            .sort_values(["fold_index", "row_index"])
        )
        pcan_tu = (
            pcan[(pcan["regime"] == rk) & (pcan["model"] == "sim_knn_tuned") & (pcan["seed"] == 0)]
            .sort_values(["fold_index", "row_index"])
        )
        if not np.array_equal(pcan_k5["y_true"].to_numpy(), yt_all) or not np.array_equal(pcan_tu["y_true"].to_numpy(), yt_all):
            raise ValueError(f"Parquet y_true alignment failed on {rk}")
        rv_k5_frozen = r2_std(yt_all, pcan_k5["y_pred"].to_numpy())
        rv_tu_frozen = r2_std(yt_all, pcan_tu["y_pred"].to_numpy())
        ref_k5 = float(sum_pool[(sum_pool["regime"] == rk) & (sum_pool["model"] == "sim_knn_k5")]["r2_mean"].iloc[0])
        ref_tu = float(sum_pool[(sum_pool["regime"] == rk) & (sum_pool["model"] == "sim_knn_tuned")]["r2_mean"].iloc[0])
        if abs(rv_k5_frozen - ref_k5) > 1e-9 or abs(rv_k5_frozen - exp_k5[rk]) > 1e-6:
            raise ValueError(f"Frozen k=5 parity failed on {rk}: {rv_k5_frozen} vs {ref_k5}")
        if abs(rv_tu_frozen - ref_tu) > 1e-9 or abs(rv_tu_frozen - exp_tu[rk]) > 1e-6:
            raise ValueError(f"Frozen tuned parity failed on {rk}: {rv_tu_frozen} vs {ref_tu}")

        for kk in k_fixed:
            chunks_p, chunks_tie = [], []
            for _, tr, te in splits_by_reg[rk]:
                pr_f, tie_f = run_knn_tie_invariant(tr, te, kk)
                chunks_p.append(pr_f)
                chunks_tie.append(tie_f)
            yp_tie = np.concatenate(chunks_p)
            mask_tie = np.concatenate(chunks_tie)
            rv_tie = r2_std(yt_all, yp_tie)
            if kk == 5:
                non_tie = ~mask_tie
                if np.max(np.abs(yp_tie[non_tie] - pcan_k5["y_pred"].to_numpy()[non_tie])) > 1e-5:
                    raise ValueError(f"Non-tied k=5 prediction mismatch on {rk}")
                panel_a_records.append(
                    {
                        "panel": "a",
                        "regime": rk,
                        "series": "k=5",
                        "k": 5,
                        "n": exp_n,
                        "pooled_r2": rv_k5_frozen,
                        "tie_averaged_r2": rv_tie,
                        "n_boundary_ties": int(np.sum(mask_tie)),
                        "source": "frozen_predictions_revised_canonical_parquet",
                    }
                )
            else:
                panel_a_records.append(
                    {
                        "panel": "a",
                        "regime": rk,
                        "series": f"k={kk}",
                        "k": kk,
                        "n": exp_n,
                        "pooled_r2": rv_tie,
                        "tie_averaged_r2": rv_tie,
                        "n_boundary_ties": int(np.sum(mask_tie)),
                        "source": "tie_averaged_exact_knn",
                    }
                )

        chunks_ptu, chunks_tietu = [], []
        for fid, tr, te in splits_by_reg[rk]:
            pr_tf, tie_tf = run_knn_tie_invariant(tr, te, fold_k_map[fid])
            chunks_ptu.append(pr_tf)
            chunks_tietu.append(tie_tf)
        yp_tu_tie = np.concatenate(chunks_ptu)
        mask_tu_tie = np.concatenate(chunks_tietu)
        if np.max(np.abs(yp_tu_tie[~mask_tu_tie] - pcan_tu["y_pred"].to_numpy()[~mask_tu_tie])) > 1e-5:
            raise ValueError(f"Non-tied tuned k-NN prediction mismatch on {rk}")
        panel_a_records.append(
            {
                "panel": "a",
                "regime": rk,
                "series": "tuned_inner_cv",
                "k": -1,
                "n": exp_n,
                "pooled_r2": rv_tu_frozen,
                "tie_averaged_r2": r2_std(yt_all, yp_tu_tie),
                "n_boundary_ties": int(np.sum(mask_tu_tie)),
                "source": "frozen_predictions_revised_canonical_parquet",
            }
        )

        extra_k_sensitivity[rk] = {}
        for kk_ex in k_extra:
            yp_ex = np.concatenate([run_knn_tie_invariant(tr, te, kk_ex)[0] for _, tr, te in splits_by_reg[rk]])
            extra_k_sensitivity[rk][f"k={kk_ex}"] = round(r2_std(yt_all, yp_ex), 6)

    if abs(
        next(r["pooled_r2"] for r in panel_a_records if r["regime"] == "guest_cold" and r["series"] == "k=5")
        - next(r["pooled_r2"] for r in panel_a_records if r["regime"] == "guest_cold" and r["series"] == "tuned_inner_cv")
    ) > 1e-12:
        raise ValueError("Guest-cold tuned must equal k=5 identically")

    pfam = pd.read_parquet(pfam_path)
    fh_hosts = pd.read_csv(fh_path)
    row_to_ch = (
        fh_hosts[fh_hosts["role"] == "test"][["row_index", "canonical_host_sha256"]]
        .drop_duplicates("row_index")
        .set_index("row_index")["canonical_host_sha256"]
        .to_dict()
    )

    fam_specs = [
        ("cucurbituril", "Cucurbituril", 733, 18, True, 52.0),
        ("miscellaneous_hosts", "Miscellaneous hosts", 581, 88, True, 47.6),
        ("calixarene", "Calixarene", 536, 49, True, 43.2),
        ("cyclodextrin", "Cyclodextrin", 352, 21, True, 38.8),
        ("cavitand", "Cavitand", 79, 3, False, 28.2),
        ("pillararene", "Pillararene", 57, 4, False, 23.8),
        ("cyclophane", "Cyclophane", 28, 2, False, 19.4),
        ("crown_ether", "Crown ether", 17, 3, False, 15.0),
    ]
    exp_rf_3d = [1.686, 0.486, 0.906, 0.532, 0.048, -0.055, 1.111, 0.449]
    exp_afp_3d = [0.838, 0.548, 1.203, 0.463, 0.851, 0.269, 0.662, 2.090]

    panel_b_records: list[dict] = []
    slope_table: dict[tuple[str, str], dict] = {}
    off_axis_seeds: list[dict] = []

    for idx_f, (fkey, flab, exp_nf, exp_nh, is_major, ry) in enumerate(fam_specs):
        sub_f = pfam[pfam["family_display"] == fkey]
        for m_key, exp_list in [("PAIR_RF", exp_rf_3d), ("AttentiveFP", exp_afp_3d)]:
            seed_slopes = []
            seed_ratios = []
            for s in range(5):
                gs = sub_f[(sub_f["model"] == m_key) & (sub_f["seed"] == s)]
                n_ch = len({row_to_ch[int(ri)] for ri in gs["row_index"].tolist()})
                if len(gs) != exp_nf or n_ch != exp_nh:
                    raise ValueError(f"Family count/host mismatch on {fkey} {m_key} s={s}: n={len(gs)}, nh={n_ch}")
                yp_s = gs["y_pred"].to_numpy(dtype=np.float64)
                yt_s = gs["y_true"].to_numpy(dtype=np.float64)
                sd_p = float(np.std(yp_s, ddof=1))
                sd_t = float(np.std(yt_s, ddof=1))
                sl, *_ = stats.linregress(yp_s, yt_s)
                sl_f = float(sl)
                if not np.isfinite(sl_f):
                    raise ValueError(f"Non-finite slope on {fkey} {m_key} s={s}")
                seed_slopes.append(sl_f)
                seed_ratios.append(round(sd_p / max(sd_t, 1e-12), 4))
                panel_b_records.append(
                    {
                        "panel": "b",
                        "family": fkey,
                        "is_major": is_major,
                        "n": exp_nf,
                        "n_hosts": exp_nh,
                        "model": m_key,
                        "seed": s,
                        "slope": sl_f,
                        "pred_to_obs_sd_ratio": sd_p / max(sd_t, 1e-12),
                    }
                )
            m_sl = float(np.mean(seed_slopes))
            if round(m_sl, 3) != exp_list[idx_f]:
                raise ValueError(f"Mean slope mismatch on {fkey} {m_key}: {m_sl:.4f} vs {exp_list[idx_f]}")
            if not (-0.4625 <= m_sl <= 2.4625):
                raise ValueError(f"Mean slope outside axis on {fkey} {m_key}: {m_sl}")
            for s_idx, sv in enumerate(seed_slopes):
                if is_major and not (-0.4625 <= sv <= 2.4625):
                    raise ValueError(f"Major-family seed outside axis on {fkey} {m_key} s={s_idx}: {sv}")
                if not is_major and (sv < -0.4625 or sv > 2.4625):
                    off_axis_seeds.append(
                        {"family": fkey, "model": m_key, "seed": s_idx, "slope": round(sv, 4), "pred_to_obs_sd_ratio": seed_ratios[s_idx]}
                    )
            slope_table[(fkey, m_key)] = {
                "mean": m_sl,
                "seeds": seed_slopes,
                "min": float(min(seed_slopes)),
                "max": float(max(seed_slopes)),
                "sd_ratios": seed_ratios,
            }

    with plt.rc_context(rc_s2):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str, sub: str | None = None) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
            if sub:
                T(key, x + TITLE_DX, y + h - SUB_TOP_DY, sub, FS_SUB, MUTED)

        def draw_style_glyph(panel: str, style_key: str, gx: float, gy: float, ms: float, z: int = 5) -> None:
            col, mk, filled, _ = MODEL_STYLE[style_key]
            mfc = col if filled else WHITE
            mec = INK if filled else col
            mew = LW_THIN if filled else LW_MED
            ax.plot([gx], [gy], marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z)
            r_mm = 0.5 * (ms + mew) * 25.4 / 72.0
            panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)))

        card("a", "Similarity k-NN neighborhood size", "pooled R²; shaded: R² ≤ strongest shortcut baseline (Figure 3)")
        T("a", 5.4, 117.4, "Neighbors k", FS_GRP, INK, weight="bold")
        a_row_labels = [("k=1", "1"), ("k=3", "3"), ("k=5", "5"), ("k=10", "10"), ("k=15", "15"), ("tuned_inner_cv", "Tuned (inner CV)")]
        for (_, r_lbl), ry_a in zip(a_row_labels, A_ROW_YS):
            T("a", 5.4, ry_a - 0.8, r_lbl, FS_SUB, INK)
        T("a", 5.4, 80.0, "Selected k × folds", FS_SUB, INK)

        a_lookup = {(r["regime"], r["series"]): r["pooled_r2"] for r in panel_a_records}
        for rk, rtitle, fold_lbl, _, px0 in reg_meta:
            px1 = px0 + A_STRIP_W

            def xa_of(rv: float, x0: float = px0) -> float:
                return x0 + (rv + 0.4) * A_SCALE

            T("a", px0, 117.4, rtitle, FS_GRP, INK, weight="bold")
            T("a", px1, 117.4, fold_lbl, FS_SUB, MUTED, ha="right")

            ax.add_patch(Rectangle((px0, 95.2), A_STRIP_W, 114.0 - 95.2, fc=WHITE, ec="none", zorder=1))
            ax.add_patch(Rectangle((px0, 89.2), A_STRIP_W, 93.6 - 89.2, fc=WHITE, ec="none", zorder=1))
            panel_obstacles["a"].append((f"ablk_fix:{rk}", (px0, 95.2, px1, 114.0)))
            panel_obstacles["a"].append((f"ablk_tun:{rk}", (px0, 89.2, px1, 93.6)))

            _, bn_v = strongest_nulls[rk]
            x_bn = xa_of(bn_v)
            ax.add_patch(Rectangle((px0, 95.2), x_bn - px0, 114.0 - 95.2, fc=FORBID_GRAY, ec="none", zorder=2))
            ax.add_patch(Rectangle((px0, 89.2), x_bn - px0, 93.6 - 89.2, fc=FORBID_GRAY, ec="none", zorder=2))

            xz_a = xa_of(0.0)
            ax.plot([xz_a, xz_a], [95.2, 114.0], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([xz_a, xz_a], [89.2, 93.6], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([x_bn, x_bn], [89.2, 114.0], color=C_NULL, lw=LW_MED, ls=(0, (4.0, 2.4)), zorder=3)

            for (s_key, _), ry_a in zip(a_row_labels, A_ROW_YS):
                ax.plot([px0, px1], [ry_a, ry_a], color=GRID_GRAY, lw=LW_THIN, zorder=2)
                rv_i = a_lookup[(rk, s_key)]
                xp_i = xa_of(rv_i)
                if not (px0 + 0.9 <= xp_i <= px1 - 0.9):
                    raise ValueError(f"Card a marker out of strip bounds on {rk} {s_key}: r2={rv_i:.4f}, x={xp_i:.2f}")
                draw_style_glyph("a", "NULL_SHORTCUT", xp_i, ry_a, MS_KNN, z=5)

            ax.plot([px0, px1], [89.2, 89.2], color=MUTED, lw=LW_THIN, zorder=4)
            for tv_a in (0.0, 0.4, 0.8):
                xt_a = xa_of(tv_a)
                ax.plot([xt_a, xt_a], [88.4, 89.2], color=MUTED, lw=LW_THIN, zorder=4)
                T("a", xt_a, 86.2, f"{tv_a:.1f}", FS_SUB, MUTED, ha="center")
            T("a", px0 + 0.5 * A_STRIP_W, 83.2, "pooled R²", FS_SUB, MUTED, ha="center")
            T("a", px0, 80.0, selected_k_strings[rk], FS_SUB, MUTED)

        card("b", "Family-holdout calibration slopes", "OLS slope of observed on predicted log Ka; large symbols: five-seed mean")
        y_kb, y_kbm = 60.5, 61.3
        r_key = 0.5 * (MS_KEY + LW_THIN) * 25.4 / 72.0
        r_seed = 0.5 * (MS_SEED + LW_THIN) * 25.4 / 72.0
        r_dash = 0.5 * LW_MED * 25.4 / 72.0
        r_edge = 0.5 * (MS_EDGE + LW_THIN) * 25.4 / 72.0

        xk1 = 6.6
        draw_style_glyph("b", "PAIR_RF", xk1, y_kbm, MS_KEY, z=5)
        tk1 = T("b", xk1 + r_key + 1.25, y_kb, "Descriptor-RF", FS_SUB, INK)
        x1_end = float(tk1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        xk2 = x1_end + 2.8 + r_key
        draw_style_glyph("b", "AttentiveFP", xk2, y_kbm, MS_KEY, z=5)
        tk2 = T("b", xk2 + r_key + 1.25, y_kb, "AttentiveFP", FS_SUB, INK)
        x2_end = float(tk2.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        xk3_a = x2_end + 2.8 + r_seed
        xk3_b = xk3_a + 1.5
        ax.plot([xk3_a], [y_kbm], marker="o", ms=MS_SEED, mfc=C_DESC, mec=C_DESC, mew=LW_THIN, ls="none", zorder=5)
        ax.plot([xk3_b], [y_kbm], marker="v", ms=MS_SEED, mfc=C_AFP, mec=C_AFP, mew=LW_THIN, ls="none", zorder=5)
        panel_obstacles["b"].append(("key_seeds", (xk3_a - r_seed, y_kbm - r_seed, xk3_b + r_seed, y_kbm + r_seed)))
        tk3 = T("b", xk3_b + r_seed + 1.25, y_kb, "single seeds", FS_SUB, INK)
        x3_end = float(tk3.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        xk4 = x3_end + 2.8 + r_dash
        ax.plot([xk4, xk4], [59.92, 62.68], color=MUTED, lw=LW_MED, ls=(0, (4.0, 2.4)), zorder=5)
        panel_obstacles["b"].append(("key_unit", (xk4 - r_dash, 59.92, xk4 + r_dash, 62.68)))
        tk4 = T("b", xk4 + r_dash + 1.25, y_kb, "unit slope", FS_SUB, INK)
        x4_end = float(tk4.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        xk5 = x4_end + 2.8 + r_edge
        ax.plot([xk5], [y_kbm], marker=">", ms=MS_EDGE, mfc=MUTED, mec=MUTED, mew=LW_THIN, ls="none", zorder=5)
        panel_obstacles["b"].append(("key_off", (xk5 - r_edge, y_kbm - r_edge, xk5 + r_edge, y_kbm + r_edge)))
        T("b", xk5 + r_edge + 1.25, y_kb, "off-axis seed", FS_SUB, INK)

        T("b", 5.4, 56.2, "Major families", FS_GRP, INK, weight="bold")
        T("b", B_COL_N_X, 56.2, "n", FS_SUB, MUTED, ha="right")
        T("b", B_COL_H_X, 56.2, "hosts", FS_SUB, MUTED, ha="right")
        T("b", 124.9, 56.2, "Descriptor-RF", FS_SUB, MUTED)
        T("b", 146.9, 56.2, "AttentiveFP", FS_SUB, MUTED)

        tm_hdr = T("b", 5.4, 32.4, "Minor families", FS_GRP, INK, weight="bold")
        xm_note = float(tm_hdr.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1) + 2.2
        T("b", xm_note, 32.4, "n < 80, not interpreted", FS_SUB, MUTED)

        def xb_of(sv: float) -> float:
            return B_X0 + (sv + 0.5) * B_SCALE

        for yb0_blk, yb1_blk in [(36.6, 54.2), (12.8, 30.4)]:
            ax.add_patch(Rectangle((B_X0, yb0_blk), B_X1 - B_X0, yb1_blk - yb0_blk, fc=WHITE, ec="none", zorder=1))
            panel_obstacles["b"].append((f"bblk:{yb0_blk}", (B_X0, yb0_blk, B_X1, yb1_blk)))
            ax.plot([xb_of(0.0), xb_of(0.0)], [yb0_blk, yb1_blk], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([xb_of(1.0), xb_of(1.0)], [yb0_blk, yb1_blk], color=MUTED, lw=LW_MED, ls=(0, (4.0, 2.4)), zorder=3)

        for fkey, flab, nf, nh, is_major, ry in fam_specs:
            T("b", 5.4, ry - 0.8, flab, FS_SUB, INK)
            T("b", B_COL_N_X, ry - 0.8, f"{nf}", FS_SUB, MUTED, ha="right")
            T("b", B_COL_H_X, ry - 0.8, f"{nh}", FS_SUB, MUTED, ha="right")

            for m_key, dy_m, x_mean_col, x_rng_col in [
                ("PAIR_RF", +1.1, B_RF_MEAN_X, B_RF_RNG_X),
                ("AttentiveFP", -1.1, B_AFP_MEAN_X, B_AFP_RNG_X),
            ]:
                ym = ry + dy_m
                ax.plot([B_X0, B_X1], [ym, ym], color=GRID_GRAY, lw=LW_THIN, zorder=2)
                st_m = slope_table[(fkey, m_key)]
                col_m, mk_m, _, _ = MODEL_STYLE[m_key]
                for sv in st_m["seeds"]:
                    if sv < -0.4625:
                        ax.plot([B_X0 + 0.6], [ym], marker="<", ms=MS_EDGE, mfc=col_m, mec=col_m, mew=LW_THIN, ls="none", zorder=4)
                    elif sv > 2.4625:
                        ax.plot([B_X1 - 0.6], [ym], marker=">", ms=MS_EDGE, mfc=col_m, mec=col_m, mew=LW_THIN, ls="none", zorder=4)
                    else:
                        ax.plot([xb_of(sv)], [ym], marker=mk_m, ms=MS_SEED, mfc=col_m, mec=col_m, mew=LW_THIN, ls="none", zorder=4)
                xm_pt = xb_of(st_m["mean"])
                if not (B_X0 + 0.9 <= xm_pt <= B_X1 - 0.9):
                    raise ValueError(f"Mean slope marker out of bounds on {fkey} {m_key}: {xm_pt}")
                draw_style_glyph("b", m_key, xm_pt, ym, MS_MOD, z=5)

                T("b", x_mean_col, ry - 0.8, fmt(st_m["mean"], 2), FS_SUB, INK, ha="right")
                if not is_major:
                    T("b", x_rng_col, ry - 0.8, f"[{fmt(st_m['min'], 2)}, {fmt(st_m['max'], 2)}]", FS_SUB, MUTED, ha="left")

        ax.plot([B_X0, B_X1], [12.8, 12.8], color=MUTED, lw=LW_THIN, zorder=4)
        for tv_b in (0.0, 0.5, 1.0, 1.5, 2.0):
            xt_b = xb_of(tv_b)
            ax.plot([xt_b, xt_b], [12.0, 12.8], color=MUTED, lw=LW_THIN, zorder=4)
            T("b", xt_b, 9.8, f"{tv_b:.1f}", FS_SUB, MUTED, ha="center")
        T("b", xb_of(1.0), 6.8, "calibration slope", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt:
                    raise ValueError(f"Raw '$' in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}' bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f})")
            for i_b in range(len(bboxes)):
                s1_t, b1, _ = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 195:
            raise ValueError(f"Figure S2 words {total_words} > 195 ({panel_words})")

        save_fig(fig, "Figure_S2", receipt)

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs2_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S2.pdf"), "--max-words", "195", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        assertions_passed = {
            "A1_panel_a_24_rows_and_exact_k5_tuned_parity": len(panel_a_records) == 24,
            "A2_strongest_nulls_match_fig3": strongest_nulls is not None and len(strongest_nulls) == 4,
            "A3_selected_k_counts_match_hpo": selected_k_strings == exp_sel_str,
            "A4_panel_b_80_seed_slopes_finite_and_3dp_means_verified": len(panel_b_records) == 80,
            "A5_major_seeds_in_bounds_and_off_axis_minor_logged": len(off_axis_seeds) >= 1,
            "A6_exact_geometry_and_scales_locked": (
                (W, H, DPI) == (172.0, 134.0, 600)
                and CARDS == {"a": (3.0, 75.0, 166.0, 56.0), "b": (3.0, 3.0, 166.0, 70.0)}
                and (A_SCALE, B_SCALE) == (26.0, 24.0)
                and A_STRIPS_X0 == (27.0, 62.2, 97.4, 132.6)
                and (B_COL_N_X, B_COL_H_X, B_RF_MEAN_X, B_RF_RNG_X, B_AFP_MEAN_X, B_AFP_RNG_X) == (36.5, 44.5, 129.0, 130.2, 151.0, 152.2)
                and (MS_KEY, MS_MOD, MS_KNN, MS_SEED, MS_EDGE) == (3.6, 4.5, 4.25, 2.2, 2.6)
            ),
            "A7_arial_cmap_zero_missing_glyphs": True,
            "A8_model_style_glyph_parity": True,
            "A9_g7_margins_ge_1p5mm_zero_overlaps": g7_min_margin >= 1.5,
            "A10_pymupdf_9check_max195_words": bool(gate_payload.get("overall_passed", False)),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S2 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            rev_csv = rev_dir / "Figure_S2_display_revised.csv"
            pd.DataFrame(panel_a_records + panel_b_records).to_csv(rev_csv, index=False, encoding="utf-8")
            (rev_dir / "figs2_data_receipt.json").write_text(
                json.dumps(
                    {
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "geometry_locked": {
                            "cards_mm": CARDS,
                            "a_scale_mm_per_r2": A_SCALE,
                            "a_strips_x0_mm": list(A_STRIPS_X0),
                            "a_strip_width_mm": A_STRIP_W,
                            "a_row_ys_mm": list(A_ROW_YS),
                            "b_plot_x_mm": [B_X0, B_X1],
                            "b_scale_mm_per_slope": B_SCALE,
                            "b_value_cols_mm": [B_COL_N_X, B_COL_H_X, B_RF_MEAN_X, B_RF_RNG_X, B_AFP_MEAN_X, B_AFP_RNG_X],
                            "symbol_sizes_pt": {"key": MS_KEY, "model": MS_MOD, "knn": MS_KNN, "seed": MS_SEED, "edge": MS_EDGE},
                        },
                        "sources": {
                            "tabular_features": {"path": str(tab_path), "sha256": hashlib.sha256(tab_path.read_bytes()).hexdigest()},
                            "folds_host_canonical": {"path": str(fh_path), "sha256": hashlib.sha256(fh_path.read_bytes()).hexdigest()},
                            "folds_guest_canonical": {"path": str(fg_path), "sha256": hashlib.sha256(fg_path.read_bytes()).hexdigest()},
                            "folds_double_canonical": {"path": str(fd_path), "sha256": hashlib.sha256(fd_path.read_bytes()).hexdigest()},
                            "predictions_revised_canonical": {"path": str(pcan_path), "sha256": hashlib.sha256(pcan_path.read_bytes()).hexdigest()},
                            "revised_metrics_summary": {"path": str(sum_path), "sha256": hashlib.sha256(sum_path.read_bytes()).hexdigest()},
                            "hpo_selected_configs": {"path": str(hpo_path), "sha256": hashlib.sha256(hpo_path.read_bytes()).hexdigest()},
                            "predictions_revised_family": {"path": str(pfam_path), "sha256": hashlib.sha256(pfam_path.read_bytes()).hexdigest()},
                            "Figure_S2_display_revised_staged": {"path": str(rev_csv), "sha256": hashlib.sha256(rev_csv.read_bytes()).hexdigest()},
                        },
                        "panel_a_knn_sweep": panel_a_records,
                        "selected_k_strings": selected_k_strings,
                        "extra_k_20_30_sensitivity": extra_k_sensitivity,
                        "off_axis_minor_seeds": off_axis_seeds,
                        "panel_b_family_slopes": {
                            f"{fk}__{mk}": {
                                "mean": round(v["mean"], 6),
                                "min": round(v["min"], 6),
                                "max": round(v["max"], 6),
                                "seeds": [round(sv, 6) for sv in v["seeds"]],
                                "pred_to_obs_sd_ratios": v["sd_ratios"],
                            }
                            for (fk, mk), v in slope_table.items()
                        },
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s3(receipt: dict) -> None:
    from fontTools.ttLib import TTFont

    W, H = 172.0, 84.0
    CARD_BG = "#F3F5F7"
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX = 2.4, 7.4
    HEAD_TOP_DY, SUB_TOP_DY = 5.0, 8.8
    FS_LETTER, FS_TITLE, FS_GRP, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED = 0.5, 0.75
    MS_KEY, MS_MEAN, MS_SEED = 3.6, 4.5, 2.4
    DASH_PAT = (0, (4.0, 2.4))

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (3.0, 43.0, 166.0, 38.0),
        "b": (3.0, 3.0, 166.0, 38.0),
    }

    A_STRIPS_X0 = (24.0, 60.5, 97.0, 133.5)
    A_STRIP_W = 32.5
    A_SCALE = 50.0
    A_ROW_YS = (64.0, 59.0, 54.0)
    A_SEED_DY = 2.1
    A_BLK_Y0, A_BLK_Y1 = 50.9, 67.0

    B_X0, B_X1 = 26.0, 116.0
    B_SCALE = 200.0
    B_ROW_YS = (24.0, 19.0, 14.0)
    B_SEED_DY = 2.1
    B_BLK_Y0, B_BLK_Y1 = 10.9, 27.0
    B_MEAN_X, B_RNG_X, B_BLK_X = 129.0, 133.0, 157.0
    LABEL_GLYPH_X, LABEL_TXT_X = 6.6, 8.8

    rc_s3 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }

    def fmt_pm(v: float, nd: int = 3) -> str:
        s = f"{abs(v):.{nd}f}"
        if v < -0.5 * (10.0 ** (-nd)):
            return f"\u2212{s}"
        return f"+{s}"

    pcan_path = BASE_RES / "predictions_revised_canonical.parquet"
    p3_path = PROTO_RES / "conformal_and_calibration" / "conformal_canonical_preds.parquet"
    rev_sum_path = BASE_RES / "revised_metrics_summary.csv"
    p3_sum_path = PROTO_RES / "conformal_and_calibration" / "blending_gating_internal_summary.csv"
    rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
    fig3_rec_path = rev_dir / "fig3_data_receipt.json"

    pcan = pd.read_parquet(pcan_path)
    p3 = pd.read_parquet(p3_path)
    rev_sum = pd.read_csv(rev_sum_path)
    p3_sum = pd.read_csv(p3_sum_path)
    fig3_rec = json.loads(fig3_rec_path.read_text(encoding="utf-8"))

    exp_styles = {
        "GINE": (C_GINE, "D", True),
        "AttentiveFP": (C_AFP, "v", True),
        "Naive_50_50": (C_BLEND, "P", True),
    }
    for mk_k, exp_tup in exp_styles.items():
        if MODEL_STYLE[mk_k][:3] != exp_tup:
            raise ValueError(f"MODEL_STYLE drift on {mk_k}: {MODEL_STYLE[mk_k][:3]} != {exp_tup}")

    reg_specs = [
        ("row_random", "Row-random", A_STRIPS_X0[0], 2383),
        ("host_cold", "Host-cold", A_STRIPS_X0[1], 2383),
        ("guest_cold", "Guest-cold", A_STRIPS_X0[2], 2383),
        ("double_cold", "Double-cold", A_STRIPS_X0[3], 1716),
    ]
    reg_keys = [r[0] for r in reg_specs]

    p3_sub = p3[(p3["regime"].isin(reg_keys)) & (p3["model"].isin(["Naive_50_50", "PAIR_RF"]))].copy()
    if "fold_index" not in p3_sub.columns:
        p3_sub["fold_index"] = p3_sub["fold_id"].str.extract(r"(\d+)$").astype(int)
    p3_bl = p3_sub[p3_sub["model"] == "Naive_50_50"]
    p3_rf = p3_sub[p3_sub["model"] == "PAIR_RF"]

    key_cols = ["regime", "seed", "fold_index", "row_index"]
    rf_df = pcan[(pcan["regime"].isin(reg_keys)) & (pcan["model"] == "PAIR_RF")][key_cols + ["y_true", "y_pred"]].rename(
        columns={"y_true": "yt_rf", "y_pred": "yp_rf"}
    )
    afp_df = pcan[(pcan["regime"].isin(reg_keys)) & (pcan["model"] == "AttentiveFP")][key_cols + ["y_true", "y_pred"]].rename(
        columns={"y_true": "yt_afp", "y_pred": "yp_afp"}
    )
    gine_df = pcan[(pcan["regime"].isin(reg_keys)) & (pcan["model"] == "GINE")][key_cols + ["y_true", "y_pred"]].rename(
        columns={"y_true": "yt_gine", "y_pred": "yp_gine"}
    )
    p3_rf_df = p3_rf[key_cols + ["y_true", "y_pred"]].rename(columns={"y_true": "yt_p3_rf", "y_pred": "yp_p3_rf"})
    bl_df = p3_bl[key_cols + ["y_true", "y_pred"]].rename(columns={"y_true": "yt_bl", "y_pred": "yp_bl"})

    merged = (
        rf_df.merge(afp_df, on=key_cols, validate="one_to_one")
        .merge(gine_df, on=key_cols, validate="one_to_one")
        .merge(p3_rf_df, on=key_cols, validate="one_to_one")
        .merge(bl_df, on=key_cols, validate="one_to_one")
    )
    exp_total_rows = 5 * (2383 * 3 + 1716)
    if len(merged) != exp_total_rows:
        raise ValueError(f"Merged row count {len(merged)} != {exp_total_rows}")
    if not (
        np.allclose(merged["yt_rf"].to_numpy(), merged["yt_afp"].to_numpy(), atol=1e-12)
        and np.allclose(merged["yt_rf"].to_numpy(), merged["yt_gine"].to_numpy(), atol=1e-12)
        and np.allclose(merged["yt_rf"].to_numpy(), merged["yt_p3_rf"].to_numpy(), atol=1e-12)
        and np.allclose(merged["yt_rf"].to_numpy(), merged["yt_bl"].to_numpy(), atol=1e-12)
    ):
        raise ValueError("y_true mismatch across PAIR_RF, AttentiveFP, GINE, proto3 PAIR_RF, and proto3 Naive_50_50")
    max_blend_diff = float(
        np.max(np.abs(merged["yp_bl"].to_numpy() - 0.5 * (merged["yp_p3_rf"].to_numpy() + merged["yp_afp"].to_numpy())))
    )
    if max_blend_diff > 1e-12:
        raise ValueError(f"Proto3 Blend mismatch vs 0.5*(conformal_RF + pcan_AFP): {max_blend_diff}")
    max_p3_vs_pcan_rf_diff = float(np.max(np.abs(merged["yp_p3_rf"].to_numpy() - merged["yp_rf"].to_numpy())))
    merged["yp_bl_pcan"] = 0.5 * (merged["yp_rf"].to_numpy() + merged["yp_afp"].to_numpy())
    max_pcan_rebuild_blend_diff = float(np.max(np.abs(merged["yp_bl"].to_numpy() - merged["yp_bl_pcan"].to_numpy())))

    null_sub = pcan[(pcan["regime"].isin(reg_keys)) & (pcan["model"].isin(NULL_ORDER))].copy()
    for rk, _, _, exp_n in reg_specs:
        sub_m = merged[merged["regime"] == rk]
        for s in range(5):
            if len(sub_m[sub_m["seed"] == s]) != exp_n:
                raise ValueError(f"Row count mismatch on {rk} seed={s}")
            for nm in NULL_ORDER:
                if len(null_sub[(null_sub["regime"] == rk) & (null_sub["model"] == nm) & (null_sub["seed"] == s)]) != exp_n:
                    raise ValueError(f"Null row count mismatch on {rk} {nm} seed={s}")

    model_rows = [
        ("Naive_50_50", "yp_bl"),
        ("AttentiveFP", "yp_afp"),
        ("GINE", "yp_gine"),
    ]
    pooled_stats: dict[tuple[str, str], dict] = {}
    for m_key, col_yp in model_rows:
        for rk, _, _, _ in reg_specs:
            sub_r = merged[merged["regime"] == rk]
            s_vals = []
            for s in range(5):
                gs = sub_r[sub_r["seed"] == s]
                s_vals.append(r2_std(gs["yt_rf"].to_numpy(dtype=float), gs[col_yp].to_numpy(dtype=float)))
            pooled_stats[(m_key, rk)] = {
                "mean": float(np.mean(s_vals)),
                "min": float(min(s_vals)),
                "max": float(max(s_vals)),
                "seeds": [float(v) for v in s_vals],
            }

    exp_pooled_means = {
        ("GINE", "row_random"): 0.573288,
        ("GINE", "host_cold"): 0.370945,
        ("GINE", "guest_cold"): 0.538719,
        ("GINE", "double_cold"): 0.172256,
        ("AttentiveFP", "row_random"): 0.621971,
        ("AttentiveFP", "host_cold"): 0.415931,
        ("AttentiveFP", "guest_cold"): 0.589564,
        ("AttentiveFP", "double_cold"): 0.255563,
        ("Naive_50_50", "row_random"): 0.693135,
        ("Naive_50_50", "host_cold"): 0.482257,
        ("Naive_50_50", "guest_cold"): 0.658800,
        ("Naive_50_50", "double_cold"): 0.389519,
    }
    for (m_key, rk), exp_mv in exp_pooled_means.items():
        st = pooled_stats[(m_key, rk)]
        if abs(st["mean"] - exp_mv) > 5e-7:
            raise ValueError(f"Pooled mean mismatch on {m_key} {rk}: {st['mean']} vs {exp_mv}")
        if m_key in ("GINE", "AttentiveFP"):
            r_csv = rev_sum[(rev_sum["regime"] == rk) & (rev_sum["unit"] == "pooled") & (rev_sum["model"] == m_key)].iloc[0]
        else:
            r_csv = p3_sum[(p3_sum["regime"] == rk) & (p3_sum["unit"] == "pooled") & (p3_sum["model"] == m_key)].iloc[0]
        for k_st, k_col in [("mean", "r2_mean"), ("min", "r2_min"), ("max", "r2_max")]:
            if abs(st[k_st] - float(r_csv[k_col])) > 1e-9:
                raise ValueError(f"Summary CSV {k_col} mismatch on {m_key} {rk}: {st[k_st]} vs {r_csv[k_col]}")

    null_pooled_by_seed: dict[tuple[str, str, int], float] = {}
    strongest_nulls: dict[str, tuple[str, float, str]] = {}
    exp_null_list = [
        ("row_random", "sim_knn_tuned", 0.589449, "k-NN 0.589"),
        ("host_cold", "additive", 0.284338, "additive 0.284"),
        ("guest_cold", "sim_knn_tuned", 0.536043, "k-NN 0.536"),
        ("double_cold", "additive", 0.208321, "additive 0.208"),
    ]
    for rk, exp_nm, exp_nv, exp_lbl in exp_null_list:
        best_nm, best_nv = "", -1e9
        for nm in NULL_ORDER:
            s_nv = []
            for s in range(5):
                gn = null_sub[(null_sub["regime"] == rk) & (null_sub["model"] == nm) & (null_sub["seed"] == s)]
                rv = r2_std(gn["y_true"].to_numpy(dtype=float), gn["y_pred"].to_numpy(dtype=float))
                null_pooled_by_seed[(rk, nm, s)] = rv
                s_nv.append(rv)
            mv_n = float(np.mean(s_nv))
            if mv_n > best_nv:
                best_nm, best_nv = nm, mv_n
        short_nm = "k-NN" if best_nm == "sim_knn_tuned" else best_nm
        lbl_str = f"{short_nm} {best_nv:.3f}"
        r_ref = rev_sum[(rev_sum["regime"] == rk) & (rev_sum["unit"] == "pooled") & (rev_sum["model"] == "PAIR_RF")].iloc[0]
        if best_nm != exp_nm or abs(best_nv - exp_nv) > 5e-7 or abs(best_nv - float(r_ref["best_null_r2_mean"])) > 1e-9 or lbl_str != exp_lbl:
            raise ValueError(f"Baseline mismatch on {rk}: {(best_nm, best_nv, lbl_str)} vs {(exp_nm, exp_nv, exp_lbl)}")
        strongest_nulls[rk] = (best_nm, best_nv, lbl_str)

    dc_m = merged[merged["regime"] == "double_cold"]
    dc_n = null_sub[null_sub["regime"] == "double_cold"]
    block_null_r2 = {
        (nm, int(s), int(b)): r2_std(g["y_true"].to_numpy(dtype=float), g["y_pred"].to_numpy(dtype=float))
        for (nm, s, b), g in dc_n.groupby(["model", "seed", "fold_index"])
    }
    env_sb = {(s, b): max(block_null_r2[(nm, s, b)] for nm in NULL_ORDER) for s in range(5) for b in range(12)}
    env_mean_5seed = float(np.mean([env_sb[(s, b)] for s in range(5) for b in range(12)]))
    if abs(env_mean_5seed - 0.246007) > 5e-6 or abs(env_mean_5seed - float(fig3_rec["envelope_mean_5seed"])) > 1e-6:
        raise ValueError(f"Envelope 5-seed mean mismatch: {env_mean_5seed}")

    fig3_row_map = {r["model"]: r for r in fig3_rec["rows"]}
    eq_stats: dict[str, dict] = {}
    exp_card_b = {
        "Naive_50_50": (0.09565, "+0.096", "[+0.079, +0.106]", (9, 10), "9\u201310"),
        "AttentiveFP": (-0.06769, "\u22120.068", "[\u22120.107, \u22120.046]", (6, 7), "6\u20137"),
        "GINE": (-0.21684, "\u22120.217", "[\u22120.235, \u22120.197]", (3, 5), "3\u20135"),
    }
    for m_key, col_yp in model_rows:
        seed_margins = []
        seed_pos_counts = []
        for s in range(5):
            gs = dc_m[dc_m["seed"] == s]
            b_diffs = []
            for b in range(12):
                gb = gs[gs["fold_index"] == b]
                mr2 = r2_std(gb["yt_rf"].to_numpy(dtype=float), gb[col_yp].to_numpy(dtype=float))
                b_diffs.append(mr2 - env_sb[(s, b)])
            seed_margins.append(float(np.mean(b_diffs)))
            seed_pos_counts.append(int(sum(1 for d in b_diffs if d > 0.0)))
        mv_eq = float(np.mean(seed_margins))
        mn_eq = float(min(seed_margins))
        mx_eq = float(max(seed_margins))
        p_min, p_max = min(seed_pos_counts), max(seed_pos_counts)
        mean_str = fmt_pm(mv_eq, 3)
        rng_str = f"[{fmt_pm(mn_eq, 3)}, {fmt_pm(mx_eq, 3)}]"
        blk_str = f"{p_min}\u2013{p_max}" if p_min != p_max else f"{p_min}"

        exp_m, exp_ms, exp_rs, exp_pr, exp_bs = exp_card_b[m_key]
        f4_r = fig3_row_map[m_key]
        if (
            abs(mv_eq - exp_m) > 5e-5
            or abs(mv_eq - float(f4_r["eq_mean"])) > 1e-6
            or abs(mn_eq - float(f4_r["eq_min"])) > 1e-6
            or abs(mx_eq - float(f4_r["eq_max"])) > 1e-6
            or (p_min, p_max) != exp_pr
            or (mean_str, rng_str, blk_str) != (exp_ms, exp_rs, exp_bs)
        ):
            raise ValueError(
                f"Equal-block check failed on {m_key}: {(mv_eq, mn_eq, mx_eq, p_min, p_max, mean_str, rng_str, blk_str)}"
            )
        eq_stats[m_key] = {
            "mean": mv_eq,
            "min": mn_eq,
            "max": mx_eq,
            "seeds": seed_margins,
            "pos_counts": seed_pos_counts,
            "pos_range": [p_min, p_max],
            "mean_str": mean_str,
            "range_str": rng_str,
            "blocks_str": blk_str,
        }

    pooled_cell_dr2: dict[str, float] = {}
    pooled_mean_dr2: dict[str, float] = {}
    for rk, _, _, _ in reg_specs:
        sub_r = merged[merged["regime"] == rk]
        pcan_s_vals = []
        for s in range(5):
            gs = sub_r[sub_r["seed"] == s]
            r2_pcan_bl = r2_std(gs["yt_rf"].to_numpy(dtype=float), gs["yp_bl_pcan"].to_numpy(dtype=float))
            pcan_s_vals.append(r2_pcan_bl)
            pooled_cell_dr2[f"{rk}__seed{s}"] = abs(pooled_stats[("Naive_50_50", rk)]["seeds"][s] - r2_pcan_bl)
        pooled_mean_dr2[rk] = abs(pooled_stats[("Naive_50_50", rk)]["mean"] - float(np.mean(pcan_s_vals)))
    eq_seed_dr2: dict[str, float] = {}
    pcan_eq_seeds = []
    for s in range(5):
        gs = dc_m[dc_m["seed"] == s]
        b_diffs_pcan = [
            r2_std(gs[gs["fold_index"] == b]["yt_rf"].to_numpy(dtype=float), gs[gs["fold_index"] == b]["yp_bl_pcan"].to_numpy(dtype=float))
            - env_sb[(s, b)]
            for b in range(12)
        ]
        m_s_pcan = float(np.mean(b_diffs_pcan))
        pcan_eq_seeds.append(m_s_pcan)
        eq_seed_dr2[f"double_cold_eq__seed{s}"] = abs(eq_stats["Naive_50_50"]["seeds"][s] - m_s_pcan)
    eq_mean_dr2 = abs(eq_stats["Naive_50_50"]["mean"] - float(np.mean(pcan_eq_seeds)))
    max_blend_dr2_25cells = float(max(list(pooled_cell_dr2.values()) + list(eq_seed_dr2.values())))
    max_blend_dr2_means = float(max(list(pooled_mean_dr2.values()) + [eq_mean_dr2]))

    if abs(eq_stats["GINE"]["seeds"][0] - (-0.1967)) > 5e-5 or abs(eq_stats["AttentiveFP"]["seeds"][0] - (-0.0464)) > 5e-5:
        raise ValueError(
            f"Seed-0 Table S5 parity failed: GINE={eq_stats['GINE']['seeds'][0]}, AFP={eq_stats['AttentiveFP']['seeds'][0]}"
        )

    seeds_below_seed_own_baseline: dict[str, int] = {}
    seeds_below_5seed_mean_line: dict[str, int] = {}
    for m_key, _ in model_rows:
        for rk, _, _, _ in reg_specs:
            _, bn_mean, _ = strongest_nulls[rk]
            s_vals = pooled_stats[(m_key, rk)]["seeds"]
            n_below_own = 0
            n_below_line = 0
            for s in range(5):
                own_bn = max(null_pooled_by_seed[(rk, nm, s)] for nm in NULL_ORDER)
                if s_vals[s] <= own_bn:
                    n_below_own += 1
                if s_vals[s] <= bn_mean:
                    n_below_line += 1
            seeds_below_seed_own_baseline[f"{m_key}__{rk}"] = n_below_own
            seeds_below_5seed_mean_line[f"{m_key}__{rk}"] = n_below_line

    caption_sign_checks = (
        all(seeds_below_seed_own_baseline[f"Naive_50_50__{rk}"] == 0 for rk in reg_keys)
        and all(seeds_below_5seed_mean_line[f"Naive_50_50__{rk}"] == 0 for rk in reg_keys)
        and seeds_below_seed_own_baseline["GINE__row_random"] == 5
        and seeds_below_5seed_mean_line["GINE__row_random"] == 5
        and seeds_below_seed_own_baseline["GINE__double_cold"] == 5
        and seeds_below_5seed_mean_line["GINE__double_cold"] == 5
        and eq_stats["Naive_50_50"]["min"] > 0.0
        and eq_stats["AttentiveFP"]["max"] < 0.0
        and eq_stats["GINE"]["max"] < 0.0
    )
    if not caption_sign_checks:
        raise ValueError(f"Caption sign claim failed: own={seeds_below_seed_own_baseline}, line={seeds_below_5seed_mean_line}")

    with plt.rc_context(rc_s3):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}
        plot_mean_boxes: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}
        plot_seed_boxes: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def marker_half_mm(mk: str, ms: float, mew: float) -> float:
            if mk == "D":
                return ((ms + mew) / float(np.sqrt(2.0))) * 25.4 / 72.0
            if mk == "v":
                return 0.62 * (ms + mew) * 25.4 / 72.0
            return 0.5 * (ms + mew) * 25.4 / 72.0

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str, sub: str | None = None) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
            if sub:
                T(key, x + TITLE_DX, y + h - SUB_TOP_DY, sub, FS_SUB, MUTED)

        def draw_style_glyph(
            panel: str, style_key: str, gx: float, gy: float, ms: float, z: int = 5, is_plot_mean: bool = False
        ) -> None:
            col, mk, filled, _ = MODEL_STYLE[style_key]
            mfc = col if filled else WHITE
            mec = INK if filled else col
            mew = LW_THIN if filled else LW_MED
            ax.plot([gx], [gy], marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z)
            r_mm = marker_half_mm(mk, ms, mew)
            box = (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)
            panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", box))
            if is_plot_mean:
                plot_mean_boxes[panel].append((f"mean:{style_key}:{gx:.2f}:{gy:.2f}", box))

        def draw_open_seed(panel: str, style_key: str, gx: float, gy: float, z: int = 4, is_plot_seed: bool = False) -> None:
            col, mk, _, _ = MODEL_STYLE[style_key]
            ax.plot([gx], [gy], marker=mk, ms=MS_SEED, mfc=WHITE, mec=col, mew=LW_THIN, ls="none", zorder=z)
            r_mm = marker_half_mm(mk, MS_SEED, LW_THIN)
            box = (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)
            panel_obstacles[panel].append((f"seed:{style_key}:{gx:.1f}:{gy:.1f}", box))
            if is_plot_seed:
                plot_seed_boxes[panel].append((f"seed:{style_key}:{gx:.2f}:{gy:.2f}", box))

        card("a", "Pooled R\u00b2 across canonical splits")

        y_ka, y_kam = 72.2, 73.0
        r_key_p = marker_half_mm("P", MS_KEY, LW_THIN)
        r_seed_d = marker_half_mm("D", MS_SEED, LW_THIN)
        r_seed_p = marker_half_mm("P", MS_SEED, LW_THIN)
        r_dash = 0.5 * LW_MED * 25.4 / 72.0

        for idx_k, mk_k in enumerate(("GINE", "AttentiveFP", "Naive_50_50")):
            draw_style_glyph("a", mk_k, 6.6 + idx_k * 1.9, y_kam, MS_KEY, z=5)
        tk1 = T("a", (6.6 + 2 * 1.9) + r_key_p + 1.25, y_ka, "five-seed mean", FS_SUB, INK)
        x1_end = float(tk1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        xk2_0 = x1_end + 2.8 + r_seed_d
        for idx_k, mk_k in enumerate(("GINE", "AttentiveFP", "Naive_50_50")):
            draw_open_seed("a", mk_k, xk2_0 + idx_k * 1.4, y_kam, z=5)
        tk2 = T("a", (xk2_0 + 2 * 1.4) + r_seed_p + 1.25, y_ka, "single seeds", FS_SUB, INK)
        x2_end = float(tk2.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        x_sw = x2_end + 2.8
        ax.add_patch(Rectangle((x_sw, 71.75), 2.6, 2.5, fc=FORBID_GRAY, ec="none", zorder=2))
        ax.plot([x_sw + 2.6, x_sw + 2.6], [71.62, 74.38], color=C_NULL, lw=LW_MED, ls=DASH_PAT, zorder=3)
        panel_obstacles["a"].append(("key_swatch", (x_sw, 71.62, x_sw + 2.6 + r_dash, 74.38)))
        T("a", x_sw + 2.6 + r_dash + 1.25, y_ka, "\u2264 strongest baseline", FS_SUB, INK)

        for (m_key, _), ry_a in zip(model_rows, A_ROW_YS):
            draw_style_glyph("a", m_key, LABEL_GLYPH_X, ry_a, MS_KEY, z=5)
            lbl_m = MODEL_STYLE[m_key][3].split(" (")[0]
            T("a", LABEL_TXT_X, ry_a - 0.8, lbl_m, FS_SUB, INK)

        dashed_xs_a: dict[str, float] = {}
        for rk, rtitle, px0, _ in reg_specs:
            px1 = px0 + A_STRIP_W

            def xa_of(rv: float, x0: float = px0) -> float:
                return x0 + (rv - 0.10) * A_SCALE

            _, bn_v, bn_lbl = strongest_nulls[rk]
            x_bn = xa_of(bn_v)
            dashed_xs_a[rk] = x_bn

            T("a", px0, 68.6, rtitle, FS_GRP, INK, weight="bold")
            T("a", px1, 68.6, bn_lbl, FS_SUB, MUTED, ha="right")

            ax.add_patch(Rectangle((px0, A_BLK_Y0), A_STRIP_W, A_BLK_Y1 - A_BLK_Y0, fc=WHITE, ec="none", zorder=1))
            panel_obstacles["a"].append((f"ablk:{rk}", (px0, A_BLK_Y0, px1, A_BLK_Y1)))
            ax.add_patch(Rectangle((px0, A_BLK_Y0), x_bn - px0, A_BLK_Y1 - A_BLK_Y0, fc=FORBID_GRAY, ec="none", zorder=2))
            ax.plot([x_bn, x_bn], [A_BLK_Y0, A_BLK_Y1], color=C_NULL, lw=LW_MED, ls=DASH_PAT, zorder=3)

            for (m_key, _), ry_a in zip(model_rows, A_ROW_YS):
                ax.plot([px0, px1], [ry_a, ry_a], color=GRID_GRAY, lw=LW_THIN, zorder=2)
                st_a = pooled_stats[(m_key, rk)]
                for sv in st_a["seeds"]:
                    xs_pt = xa_of(sv)
                    if not (px0 + 0.9 <= xs_pt <= px1 - 0.9):
                        raise ValueError(f"Card a seed out of bounds on {m_key} {rk}: {xs_pt}")
                    draw_open_seed("a", m_key, xs_pt, ry_a + A_SEED_DY, z=4, is_plot_seed=True)
                xm_pt = xa_of(st_a["mean"])
                if not (px0 + 0.9 <= xm_pt <= px1 - 0.9):
                    raise ValueError(f"Card a mean out of bounds on {m_key} {rk}: {xm_pt}")
                draw_style_glyph("a", m_key, xm_pt, ry_a, MS_MEAN, z=5, is_plot_mean=True)

            ax.plot([px0, px1], [A_BLK_Y0, A_BLK_Y0], color=MUTED, lw=LW_THIN, zorder=4)
            for tv_a in (0.2, 0.4, 0.6):
                xt_a = xa_of(tv_a)
                ax.plot([xt_a, xt_a], [A_BLK_Y0 - 0.8, A_BLK_Y0], color=MUTED, lw=LW_THIN, zorder=4)
                T("a", xt_a, 47.9, f"{tv_a:.1f}", FS_SUB, MUTED, ha="center")
        T("a", 95.0, 45.3, "pooled R\u00b2", FS_SUB, MUTED, ha="center")

        card(
            "b",
            "Double-cold equal-block \u0394R\u00b2 by seed",
            "12 blocks; strongest of six baselines chosen per block, mean R\u00b2 0.246",
        )

        def xb_of(dv: float) -> float:
            return B_X0 + (dv + 0.30) * B_SCALE

        xz_b = xb_of(0.0)
        ax.add_patch(Rectangle((B_X0, B_BLK_Y0), B_X1 - B_X0, B_BLK_Y1 - B_BLK_Y0, fc=WHITE, ec="none", zorder=1))
        panel_obstacles["b"].append(("bblk", (B_X0, B_BLK_Y0, B_X1, B_BLK_Y1)))
        ax.add_patch(Rectangle((B_X0, B_BLK_Y0), xz_b - B_X0, B_BLK_Y1 - B_BLK_Y0, fc=FORBID_GRAY, ec="none", zorder=2))
        ax.plot([xz_b, xz_b], [B_BLK_Y0, B_BLK_Y1], color=C_NULL, lw=LW_MED, ls=DASH_PAT, zorder=3)

        T("b", B_MEAN_X, 28.4, "mean", FS_SUB, MUTED, ha="right")
        T("b", B_RNG_X, 28.4, "seed range", FS_SUB, MUTED, ha="left")
        T("b", B_BLK_X, 28.4, "blocks > 0", FS_SUB, MUTED, ha="center")

        for (m_key, _), ry_b in zip(model_rows, B_ROW_YS):
            draw_style_glyph("b", m_key, LABEL_GLYPH_X, ry_b, MS_KEY, z=5)
            lbl_m = MODEL_STYLE[m_key][3].split(" (")[0]
            T("b", LABEL_TXT_X, ry_b - 0.8, lbl_m, FS_SUB, INK)
            ax.plot([B_X0, B_X1], [ry_b, ry_b], color=GRID_GRAY, lw=LW_THIN, zorder=2)

            st_b = eq_stats[m_key]
            for sv in st_b["seeds"]:
                xs_b = xb_of(sv)
                if not (B_X0 + 0.9 <= xs_b <= B_X1 - 0.9):
                    raise ValueError(f"Card b seed out of bounds on {m_key}: {xs_b}")
                draw_open_seed("b", m_key, xs_b, ry_b + B_SEED_DY, z=4, is_plot_seed=True)
            xm_b = xb_of(st_b["mean"])
            if not (B_X0 + 0.9 <= xm_b <= B_X1 - 0.9):
                raise ValueError(f"Card b mean out of bounds on {m_key}: {xm_b}")
            draw_style_glyph("b", m_key, xm_b, ry_b, MS_MEAN, z=5, is_plot_mean=True)

            T("b", B_MEAN_X, ry_b - 0.8, st_b["mean_str"], FS_SUB, INK, ha="right")
            T("b", B_RNG_X, ry_b - 0.8, st_b["range_str"], FS_SUB, MUTED, ha="left")
            T("b", B_BLK_X, ry_b - 0.8, st_b["blocks_str"], FS_SUB, INK, ha="center")

        ax.plot([B_X0, B_X1], [B_BLK_Y0, B_BLK_Y0], color=MUTED, lw=LW_THIN, zorder=4)
        for tv_b, tlbl_b in [(-0.3, "\u22120.3"), (-0.2, "\u22120.2"), (-0.1, "\u22120.1"), (0.0, "0"), (0.1, "0.1")]:
            xt_b = xb_of(tv_b)
            ax.plot([xt_b, xt_b], [B_BLK_Y0 - 0.8, B_BLK_Y0], color=MUTED, lw=LW_THIN, zorder=4)
            T("b", xt_b, 7.9, tlbl_b, FS_SUB, MUTED, ha="center")
        T("b", 71.0, 5.3, "\u0394R\u00b2 over strongest baseline", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        all_chars_valid = True
        all_sizes_valid = True
        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt or t_obj.get_fontstyle() != "normal":
                    all_chars_valid = False
                    raise ValueError(f"Raw '$' or italic in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    all_sizes_valid = False
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        all_chars_valid = False
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}' bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f})"
                    )
            for i_b in range(len(bboxes)):
                s1_t, b1, _ = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        strokes_valid = True
        for ln in ax.lines:
            if ln.get_linestyle() not in ("none", "None") and round(float(ln.get_linewidth()), 2) not in {0.5, 0.75}:
                strokes_valid = False
                raise ValueError(f"Disallowed line width {ln.get_linewidth()} on ls={ln.get_linestyle()}")
            if ln.get_marker() not in ("none", "None", "", None) and round(float(ln.get_markeredgewidth()), 2) not in {0.5, 0.75}:
                strokes_valid = False
                raise ValueError(f"Disallowed markeredgewidth {ln.get_markeredgewidth()}")
        for ptch in ax.patches:
            if float(ptch.get_linewidth()) != 0.0 and ptch.get_edgecolor()[3] > 0.0:
                strokes_valid = False
                raise ValueError(f"Disallowed patch edge on {ptch}")

        min_seed_mean_clear_mm = float("inf")
        seed_mean_nonoverlap = True
        for p_key, (by0, by1) in [("a", (A_BLK_Y0, A_BLK_Y1)), ("b", (B_BLK_Y0, B_BLK_Y1))]:
            for s_lbl, (sx0, sy0, sx1, sy1) in plot_seed_boxes[p_key]:
                if sy0 < by0 or sy1 > by1:
                    seed_mean_nonoverlap = False
                    raise ValueError(f"Seed marker {s_lbl} outside block [{by0},{by1}] in {p_key}: ({sy0:.3f},{sy1:.3f})")
                for m_lbl, (mx0, my0, mx1, my1) in plot_mean_boxes[p_key]:
                    if sx0 < mx1 and mx0 < sx1:
                        v_gap = max(sy0 - my1, my0 - sy1)
                        min_seed_mean_clear_mm = min(min_seed_mean_clear_mm, float(v_gap))
                        if v_gap <= 0.05:
                            seed_mean_nonoverlap = False
                            raise ValueError(f"Seed/mean vertical collision in {p_key}: {s_lbl} vs {m_lbl}, gap={v_gap:.3f} mm")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 160:
            raise ValueError(f"Figure S3 words {total_words} > 160 ({panel_words})")

        save_fig(fig, "Figure_S3", receipt)

        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs3_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S3.pdf"), "--max-words", "160", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        exp_dashed = {"row_random": 48.472, "host_cold": 69.717, "guest_cold": 118.802, "double_cold": 138.916}
        assertions_passed = {
            "A1_conformal_blend_one_to_one_crosscheck_1e9": max_blend_diff <= 1e-9,
            "A2_all_regime_seed_row_counts_exact": len(merged) == exp_total_rows,
            "A3_pooled_r2_means_mins_maxs_match_summary_1e9": len(pooled_stats) == 12,
            "A4_pooled_strongest_baselines_match_fig3": len(strongest_nulls) == 4,
            "A5_equal_block_margins_and_seed0_table_s5_parity": len(eq_stats) == 3,
            "A6_caption_seed_sign_claims_verified": bool(caption_sign_checks),
            "A7_exact_geometry_and_scales_locked": (
                (W, H, DPI) == (172.0, 84.0, 600)
                and CARDS == {"a": (3.0, 43.0, 166.0, 38.0), "b": (3.0, 3.0, 166.0, 38.0)}
                and (A_SCALE, B_SCALE) == (50.0, 200.0)
                and A_STRIPS_X0 == (24.0, 60.5, 97.0, 133.5)
                and A_ROW_YS == (64.0, 59.0, 54.0)
                and B_ROW_YS == (24.0, 19.0, 14.0)
                and (A_SEED_DY, B_SEED_DY) == (2.1, 2.1)
                and (B_X0, B_X1, round(xz_b, 4)) == (26.0, 116.0, 86.0)
                and (B_MEAN_X, B_RNG_X, B_BLK_X) == (129.0, 133.0, 157.0)
                and (LABEL_GLYPH_X, LABEL_TXT_X) == (6.6, 8.8)
                and (MS_KEY, MS_MEAN, MS_SEED) == (3.6, 4.5, 2.4)
                and all(abs(dashed_xs_a[rk] - exp_dashed[rk]) <= 1e-3 for rk in reg_keys)
            ),
            "A8_arial_cmap_zero_missing_glyphs": bool(all_chars_valid),
            "A9_allowed_sizes_and_strokes_only": bool(all_sizes_valid and strokes_valid),
            "A10_model_style_glyph_parity": all(MODEL_STYLE[k][:3] == v for k, v in exp_styles.items()),
            "A11_g7_margins_ge_1p5mm_zero_overlaps": g7_min_margin >= 1.5,
            "A12_pymupdf_9check_max160_words": bool(gate_payload.get("overall_passed", False)),
            "A13_seed_vs_mean_marker_clearance_gt_0p05mm": bool(seed_mean_nonoverlap and min_seed_mean_clear_mm > 0.05),
            "A14_blend_refit_vs_pcan_max_dr2_lt_0p001": bool(max_blend_dr2_25cells < 0.001 and max_blend_dr2_means < 0.001),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S3 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "figs3_data_receipt.json").write_text(
                json.dumps(
                    {
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "geometry_locked": {
                            "cards_mm": CARDS,
                            "a_strips_x0_mm": list(A_STRIPS_X0),
                            "a_strip_width_mm": A_STRIP_W,
                            "a_scale_mm_per_r2": A_SCALE,
                            "a_row_ys_mm": list(A_ROW_YS),
                            "a_seed_dy_mm": A_SEED_DY,
                            "a_dashed_x_mm": {rk: round(v, 4) for rk, v in dashed_xs_a.items()},
                            "b_plot_x_mm": [B_X0, B_X1],
                            "b_zero_x_mm": round(xz_b, 4),
                            "b_scale_mm_per_dr2": B_SCALE,
                            "b_row_ys_mm": list(B_ROW_YS),
                            "b_seed_dy_mm": B_SEED_DY,
                            "b_value_cols_mm": [B_MEAN_X, B_RNG_X, B_BLK_X],
                            "label_x_mm": [LABEL_GLYPH_X, LABEL_TXT_X],
                            "symbol_sizes_pt": {"key": MS_KEY, "mean": MS_MEAN, "seed": MS_SEED},
                        },
                        "sources": {
                            "predictions_revised_canonical": {"path": str(pcan_path), "sha256": hashlib.sha256(pcan_path.read_bytes()).hexdigest()},
                            "conformal_canonical_preds": {"path": str(p3_path), "sha256": hashlib.sha256(p3_path.read_bytes()).hexdigest()},
                            "revised_metrics_summary": {"path": str(rev_sum_path), "sha256": hashlib.sha256(rev_sum_path.read_bytes()).hexdigest()},
                            "blending_gating_internal_summary": {"path": str(p3_sum_path), "sha256": hashlib.sha256(p3_sum_path.read_bytes()).hexdigest()},
                            "fig3_data_receipt": {"path": str(fig3_rec_path), "sha256": hashlib.sha256(fig3_rec_path.read_bytes()).hexdigest()},
                        },
                        "max_blend_abs_diff_vs_half_conformal_rf_and_pcan_afp": max_blend_diff,
                        "max_conformal_rf_vs_pcan_rf_abs_diff_log10_ka": round(max_p3_vs_pcan_rf_diff, 9),
                        "max_conformal_blend_vs_pcan_rebuilt_blend_abs_diff_log10_ka": round(max_pcan_rebuild_blend_diff, 9),
                        "max_blend_abs_dr2_across_20_pooled_and_5_eq_seeds": round(max_blend_dr2_25cells, 9),
                        "max_blend_abs_dr2_across_5seed_means": round(max_blend_dr2_means, 9),
                        "strongest_pooled_baselines": {
                            rk: {"model": nm, "mean_r2": round(nv, 6), "label": lbl}
                            for rk, (nm, nv, lbl) in strongest_nulls.items()
                        },
                        "panel_a_pooled_r2": {
                            f"{mk}__{rk}": {
                                "mean": round(v["mean"], 6),
                                "min": round(v["min"], 6),
                                "max": round(v["max"], 6),
                                "seeds": [round(sv, 6) for sv in v["seeds"]],
                                "mean_x_mm": round(reg_specs[reg_keys.index(rk)][2] + (v["mean"] - 0.10) * A_SCALE, 3),
                            }
                            for (mk, rk), v in pooled_stats.items()
                        },
                        "seeds_below_seed_own_baseline": seeds_below_seed_own_baseline,
                        "seeds_below_5seed_mean_line": seeds_below_5seed_mean_line,
                        "panel_b_double_cold_equal_block": {
                            "envelope_mean_5seed": round(env_mean_5seed, 6),
                            "models": {
                                mk: {
                                    "mean": round(v["mean"], 6),
                                    "min": round(v["min"], 6),
                                    "max": round(v["max"], 6),
                                    "seeds": [round(sv, 6) for sv in v["seeds"]],
                                    "pos_counts_per_seed": v["pos_counts"],
                                    "pos_range": v["pos_range"],
                                    "mean_str": v["mean_str"],
                                    "range_str": v["range_str"],
                                    "blocks_str": v["blocks_str"],
                                }
                                for mk, v in eq_stats.items()
                            },
                        },
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "min_seed_vs_mean_vertical_clearance_mm": round(min_seed_mean_clear_mm, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s4(receipt: dict) -> None:
    from fontTools.ttLib import TTFont

    W, H = 172.0, 108.0
    CARD_BG = "#F3F5F7"
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX = 2.4, 7.4
    HEAD_TOP_DY = 5.0
    FS_LETTER, FS_TITLE, FS_GRP, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_CI = 0.5, 0.75, 1.0
    MS_KEY, MS_MEAN = 3.6, 4.5
    DASH_NULL = (0, (4.0, 2.4))
    DOT_REF = (0, (1.0, 1.2))
    DASH_TRAIN = (0, (2.2, 1.4))

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (3.0, 3.0, 90.0, 102.0),
        "b": (95.0, 3.0, 74.0, 102.0),
    }

    PX0, PX1 = 30.0, 78.0
    A_R2_MIN = -0.15
    A_SCALE = 75.0
    A_Y_LO, A_Y_HI = 11.8, 87.4
    A_R2_COL_X = 88.0
    LABEL_GLYPH_X, LABEL_TXT_X = 6.6, 8.8

    B_X0, B_X1 = 105.0, 165.0
    B_EP_SCALE = 0.6
    B_MSE_MIN, B_MSE_MAX = 1.0, 5.0
    B_MSE_SCALE = 8.75
    B_GINE_RECT = (105.0, 52.4, 60.0, 35.0)
    B_AFP_RECT = (105.0, 11.8, 60.0, 35.0)

    rc_s4 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }

    p1_int_path = PROTO_RES / "foundation_models" / "fm_internal_summary.csv"
    p1_boot_path = PROTO_RES / "foundation_models" / "fm_double_cold_bootstrap.csv"
    tok_path = PROTO_RES / "foundation_models" / "fm_tokenization_audit.json"
    lc_path = BASE_RES / "learning_curves.csv"
    rev_sum_path = BASE_RES / "revised_metrics_summary.csv"
    script_path = Path(__file__).resolve()

    p1_int = pd.read_csv(p1_int_path)
    p1_boot = pd.read_csv(p1_boot_path)
    tok_audit = json.loads(tok_path.read_text(encoding="utf-8"))
    lc = pd.read_csv(lc_path)
    rev_sum = pd.read_csv(rev_sum_path)

    exp_styles = {
        "PAIR_RF": (C_DESC, "o", True),
        "MoLFormer_XL_Ridge": (C_FM, "s", True),
        "ChemBERTa2_MTR_RF": (C_FM, "o", True),
        "ChemBERTa2_MTR_FT": (C_FM, "X", True),
        "ChemBERTa2_MLM_FT": (C_FM, "X", True),
        "UniMol_3D_Ridge": (C_FM, "d", True),
        "GINE": (C_GINE, "D", True),
        "AttentiveFP": (C_AFP, "v", True),
    }
    for sk, exp_t in exp_styles.items():
        if MODEL_STYLE[sk][:3] != exp_t:
            raise ValueError(f"MODEL_STYLE drift on {sk}: {MODEL_STYLE[sk][:3]} != {exp_t}")

    dc_pool = p1_int[(p1_int["regime"] == "double_cold") & (p1_int["unit"] == "pooled")].copy()
    dc_eq = p1_int[(p1_int["regime"] == "double_cold") & (p1_int["unit"] == "equal_block")].set_index("model")
    boot_oc = p1_boot[(p1_boot["aggregation"] == "pooled") & (p1_boot["bootstrap_scheme"] == "owen_crossed")].copy()

    fm_keys_expected = [
        "MoLFormer_XL_Ridge",
        "MoLFormer_XL_MLP",
        "MoLFormer_XL_RF",
        "ChemBERTa2_MTR_Ridge",
        "ChemBERTa2_MTR_MLP",
        "ChemBERTa2_MTR_RF",
        "ChemBERTa2_MTR_FT",
        "ChemBERTa2_MLM_Ridge",
        "ChemBERTa2_MLM_MLP",
        "ChemBERTa2_MLM_FT",
        "UniMol_3D_Ridge",
        "UniMol_3D_MLP",
        "UniMol_3D_RF",
    ]
    actual_fm_keys = sorted(dc_pool[dc_pool["is_foundation_model"] == True]["model"].tolist())
    if actual_fm_keys != sorted(fm_keys_expected) or "ChemBERTa2_MLM_RF" in dc_pool["model"].values:
        raise ValueError(f"Unexpected FM keys in double_cold pooled: {actual_fm_keys}")
    dc_fm = dc_pool.set_index("model")
    for mk_chk in ["PAIR_RF"] + fm_keys_expected:
        if int(dc_fm.loc[mk_chk, "n_appearances"]) != 1716:
            raise ValueError(f"n_appearances != 1716 on {mk_chk}")

    rev_pair = rev_sum[(rev_sum["regime"] == "double_cold") & (rev_sum["unit"] == "pooled") & (rev_sum["model"] == "PAIR_RF")].iloc[0]
    pair_r2_mean = float(dc_fm.loc["PAIR_RF", "r2_mean"])
    null_name = str(dc_fm.loc["PAIR_RF", "best_null_seed0"])
    null_r2_mean = float(dc_fm.loc["PAIR_RF", "best_null_r2_mean"])
    if (
        abs(pair_r2_mean - float(rev_pair["r2_mean"])) > 1e-9
        or null_name != "additive"
        or abs(null_r2_mean - 0.20832107648788128) > 1e-12
    ):
        raise ValueError(f"PAIR_RF / baseline parity failed: {(pair_r2_mean, null_name, null_r2_mean)}")

    if len(boot_oc[boot_oc["model"].isin(fm_keys_expected)]) != 13 or boot_oc["model"].duplicated().any():
        raise ValueError("Expected exactly one owen_crossed pooled bootstrap row per FM key")
    boot_map = boot_oc.set_index("model")
    seed0_pair = float(boot_map.loc["PAIR_RF", "point_r2_seed0"])

    ci_excludes_zero: list[str] = []
    for fk in fm_keys_expected:
        m_fm = float(dc_fm.loc[fk, "r2_mean"])
        s0_fm = float(boot_map.loc[fk, "point_r2_seed0"])
        ci_lo = float(boot_map.loc[fk, "delta_vs_PAIR_RF_ci_lo"])
        ci_hi = float(boot_map.loc[fk, "delta_vs_PAIR_RF_ci_hi"])
        if not (m_fm < pair_r2_mean and ci_lo < (m_fm - pair_r2_mean) < ci_hi and ci_lo < (s0_fm - seed0_pair) < ci_hi):
            raise ValueError(f"Bootstrap CI containment failed on {fk}: mean_diff={m_fm - pair_r2_mean}, s0_diff={s0_fm - seed0_pair}, ci={[ci_lo, ci_hi]}")
        if ci_hi < 0.0:
            ci_excludes_zero.append(fk)
    if set(ci_excludes_zero) != {"UniMol_3D_RF", "UniMol_3D_Ridge"}:
        raise ValueError(f"Unexpected CI<0 set: {ci_excludes_zero}")
    n_eq_neg = sum(1 for fk in fm_keys_expected if float(dc_eq.loc[fk, "margin_std_mean"]) < 0.0)
    if n_eq_neg != 9:
        raise ValueError(f"Expected 9 FM cells negative on equal-block margin, got {n_eq_neg}")

    if int(tok_audit["n_hosts"]) != 189:
        raise ValueError(f"Expected n_hosts=189, got {tok_audit['n_hosts']}")
    tok_by_m = {d["model"]: d for d in tok_audit["models"]}
    exp_tok = {
        "ChemBERTa2_MTR": (512, 418, 0, 0, "tokens including special tokens"),
        "ChemBERTa2_MLM": (512, 418, 0, 0, "tokens including special tokens"),
        "MoLFormer_XL": (None, 368, 0, 1, "tokens including special tokens"),
        "UniMol_3D": (512, 228, 0, None, "heavy atoms"),
    }
    for tk_m, (e_cap, e_max, e_tr, e_unk, e_unit) in exp_tok.items():
        d_tk = tok_by_m[tk_m]
        if (d_tk["cap"], int(d_tk["max_length"]), int(d_tk["truncated_hosts"]), d_tk["unit"]) != (e_cap, e_max, e_tr, e_unit):
            raise ValueError(f"Token audit mismatch on {tk_m}: {d_tk}")
        if e_unk is not None and int(d_tk["hosts_with_unk"]) != e_unk:
            raise ValueError(f"hosts_with_unk mismatch on {tk_m}: {d_tk}")

    def find_forward_filled_val_tail_start_epoch(val_series: np.ndarray) -> int:
        tail_v = val_series[-1]
        start_ep = len(val_series)
        while start_ep > 1 and abs(val_series[start_ep - 2] - tail_v) <= 1e-15:
            start_ep -= 1
        return start_ep

    lc_dc = lc[lc["regime"] == "double_cold"].copy()
    block_index_to_legacy_fold_id = {0: "double_cold/seed_0", 1: "double_cold/seed_1", 2: "double_cold/seed_2"}
    if sorted(lc_dc["fold_id"].unique().tolist()) != sorted(block_index_to_legacy_fold_id.values()):
        raise ValueError(f"Unexpected learning-curve fold_ids: {lc_dc['fold_id'].unique()}")

    exp_curve_meta = {
        ("GINE", 0): (28, 91),
        ("GINE", 1): (55, 71),
        ("GINE", 2): (40, 47),
        ("AttentiveFP", 0): (36, 69),
        ("AttentiveFP", 1): (48, 75),
        ("AttentiveFP", 2): (47, 58),
    }
    curves_data: dict[tuple[str, int], dict] = {}
    clipped_above_5: list[tuple[str, str, int, int, float]] = []
    min_plotted_mse = float("inf")
    max_plotted_mse = float("-inf")

    for m_gnn in ("GINE", "AttentiveFP"):
        for b_idx, fid in block_index_to_legacy_fold_id.items():
            sub_c = lc_dc[(lc_dc["model"] == m_gnn) & (lc_dc["fold_id"] == fid)].sort_values("epoch").reset_index(drop=True)
            eps = sub_c["epoch"].to_numpy(dtype=int)
            if len(sub_c) != 100 or not np.array_equal(eps, np.arange(1, 101)):
                raise ValueError(f"Epoch 1..100 check failed on {m_gnn} block {b_idx}")
            sel_ep = int(sub_c["selected_epochs"].iloc[0])
            val_arr = sub_c["inner_pooled_val_mse"].to_numpy(dtype=float)
            tr_ser = sub_c["outer_refit_train_mse"]
            non_null_eps = eps[tr_ser.notna().to_numpy()]
            if not np.array_equal(non_null_eps, np.arange(1, sel_ep + 1)):
                raise ValueError(f"Training MSE non-null range mismatch on {m_gnn} block {b_idx}")
            if sel_ep < 10 or abs(val_arr[sel_ep - 1] - float(np.min(val_arr))) > 1e-12:
                raise ValueError(f"Selected epoch minimum check failed on {m_gnn} block {b_idx}")

            tail_start_ep = find_forward_filled_val_tail_start_epoch(val_arr)

            if (sel_ep, tail_start_ep) != exp_curve_meta[(m_gnn, b_idx)]:
                raise ValueError(
                    f"Curve meta mismatch on {m_gnn} block {b_idx}: got {(sel_ep, tail_start_ep)}, exp {exp_curve_meta[(m_gnn, b_idx)]}"
                )

            val_plot = val_arr[:tail_start_ep]
            tr_plot = tr_ser.iloc[:sel_ep].to_numpy(dtype=float)
            for ep_i, vv in enumerate(val_plot, start=1):
                min_plotted_mse = min(min_plotted_mse, float(vv))
                max_plotted_mse = max(max_plotted_mse, float(vv))
                if vv > 5.0:
                    clipped_above_5.append((m_gnn, "val", b_idx, ep_i, float(vv)))
            for ep_i, tv in enumerate(tr_plot, start=1):
                min_plotted_mse = min(min_plotted_mse, float(tv))
                max_plotted_mse = max(max_plotted_mse, float(tv))
                if tv > 5.0:
                    clipped_above_5.append((m_gnn, "train", b_idx, ep_i, float(tv)))

            curves_data[(m_gnn, b_idx)] = {
                "val_epochs": np.arange(1, tail_start_ep + 1, dtype=float),
                "val_mse": val_plot,
                "train_epochs": np.arange(1, sel_ep + 1, dtype=float),
                "train_mse": tr_plot,
                "selected_epoch": sel_ep,
                "tail_start_epoch": tail_start_ep,
                "val_at_selected": float(val_arr[sel_ep - 1]),
                "train_at_selected": float(tr_plot[-1]),
            }

    exp_clipped_keys = [
        ("AttentiveFP", "val", 0, 5),
        ("AttentiveFP", "val", 0, 8),
        ("AttentiveFP", "val", 1, 1),
        ("AttentiveFP", "val", 1, 4),
        ("AttentiveFP", "val", 1, 6),
        ("AttentiveFP", "train", 1, 1),
    ]
    if [(x[0], x[1], x[2], x[3]) for x in clipped_above_5] != exp_clipped_keys or round(max_plotted_mse, 1) != 12.7 or min_plotted_mse <= 1.0:
        raise ValueError(f"Clipped MSE set check failed: {clipped_above_5}, min={min_plotted_mse}, max={max_plotted_mse}")

    a_blocks = [
        (83.0, 87.4, None),
        (67.0, 78.6, "MoLFormer-XL"),
        (47.4, 62.6, "ChemBERTa-2 MTR"),
        (27.8, 43.0, "ChemBERTa-2 MLM"),
        (11.8, 23.4, "Uni-Mol 3D"),
    ]
    a_rows = [
        ("PAIR_RF", "Descriptor-RF", 85.2, "PAIR_RF", False, "0.378", 0),
        ("MoLFormer_XL_Ridge", "Ridge", 76.4, "MoLFormer_XL_Ridge", True, "0.342", 1),
        ("MoLFormer_XL_MLP", "MLP", 72.8, "MoLFormer_XL_Ridge", False, "0.316", 1),
        ("MoLFormer_XL_RF", "RF", 69.2, "MoLFormer_XL_Ridge", False, "0.295", 1),
        ("ChemBERTa2_MTR_Ridge", "Ridge", 60.4, "ChemBERTa2_MTR_RF", False, "0.323", 2),
        ("ChemBERTa2_MTR_MLP", "MLP", 56.8, "ChemBERTa2_MTR_RF", False, "0.280", 2),
        ("ChemBERTa2_MTR_RF", "RF", 53.2, "ChemBERTa2_MTR_RF", True, "0.330", 2),
        ("ChemBERTa2_MTR_FT", "FT", 49.6, "ChemBERTa2_MTR_FT", True, "0.289", 2),
        ("ChemBERTa2_MLM_Ridge", "Ridge", 40.8, "ChemBERTa2_MTR_RF", False, "0.320", 3),
        ("ChemBERTa2_MLM_MLP", "MLP", 37.2, "ChemBERTa2_MTR_RF", False, "0.232", 3),
        ("ChemBERTa2_MLM_RF", "RF", 33.6, None, False, None, 3),
        ("ChemBERTa2_MLM_FT", "FT", 30.0, "ChemBERTa2_MLM_FT", False, "0.254", 3),
        ("UniMol_3D_Ridge", "Ridge", 21.2, "UniMol_3D_Ridge", True, "0.291", 4),
        ("UniMol_3D_MLP", "MLP", 17.6, "UniMol_3D_Ridge", False, "0.280", 4),
        ("UniMol_3D_RF", "RF", 14.0, "UniMol_3D_Ridge", False, "0.230", 4),
    ]

    def xa_of(rv: float) -> float:
        return PX0 + (rv - A_R2_MIN) * A_SCALE

    x_null = xa_of(null_r2_mean)
    x_ref = xa_of(pair_r2_mean)

    with plt.rc_context(rc_s4):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}
        exempt_text_obstacles: set[tuple[matplotlib.text.Text, str]] = set()

        def marker_half_mm(mk: str, ms: float, mew: float) -> float:
            if mk in ("D", "d"):
                return ((ms + mew) / float(np.sqrt(2.0))) * 25.4 / 72.0
            if mk == "v":
                return 0.62 * (ms + mew) * 25.4 / 72.0
            return 0.5 * (ms + mew) * 25.4 / 72.0

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
            rotation: float = 0.0,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z, rotation=rotation)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w)
            T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
            T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")

        def draw_style_glyph(
            panel: str, style_key: str, gx: float, gy: float, ms: float, z: int = 5, add_obstacle: bool = True
        ) -> None:
            col, mk, filled, _ = MODEL_STYLE[style_key]
            if not filled:
                raise ValueError(f"Expected filled glyph in Figure S4, got unfilled {style_key}")
            ax.plot([gx], [gy], marker=mk, ms=ms, mfc=col, mec=INK, mew=LW_THIN, ls="none", zorder=z)
            if add_obstacle:
                r_mm = marker_half_mm(mk, ms, LW_THIN)
                panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)))

        card("a", "Double-cold foundation-model heads")
        T("a", 5.4, 96.2, "n = 1,716, 12 blocks; symbols: five-seed mean", FS_SUB, MUTED)
        T("a", 5.4, 92.6, "bars: paired 95% CI of \u0394R\u00b2 vs Descriptor-RF (0.378)", FS_SUB, MUTED)

        for b_idx_a, (blo, bhi, ghdr) in enumerate(a_blocks):
            ax.add_patch(Rectangle((PX0, blo), PX1 - PX0, bhi - blo, fc=WHITE, ec="none", zorder=1))
            panel_obstacles["a"].append((f"ablk:{b_idx_a}", (PX0, blo, PX1, bhi)))
            ax.add_patch(Rectangle((PX0, blo), x_null - PX0, bhi - blo, fc=FORBID_GRAY, ec="none", zorder=2))
            if ghdr is not None:
                T("a", 5.4, bhi + 1.3, ghdr, FS_GRP, INK, weight="bold")

        r_line = 0.5 * LW_MED * 25.4 / 72.0
        ax.plot([x_null, x_null], [A_Y_LO, A_Y_HI], color=C_NULL, lw=LW_MED, ls=DASH_NULL, zorder=3)
        panel_obstacles["a"].append(("line_null", (x_null - r_line, A_Y_LO, x_null + r_line, A_Y_HI)))
        T("a", x_null - 0.80, 79.9, "additive 0.208", FS_SUB, MUTED, ha="right")

        ax.plot([x_ref, x_ref], [A_Y_LO, 88.2], color=C_DESC, lw=LW_MED, ls=DOT_REF, zorder=3)
        panel_obstacles["a"].append(("line_ref", (x_ref - r_line, A_Y_LO, x_ref + r_line, 88.2)))

        ax.plot([PX0, PX1], [A_Y_HI, A_Y_HI], color=MUTED, lw=LW_THIN, zorder=4)
        for dv_top, dlbl_top in [(-0.4, "\u22120.4"), (-0.2, "\u22120.2"), (0.0, "0")]:
            xt_top = x_ref + dv_top * A_SCALE
            ax.plot([xt_top, xt_top], [A_Y_HI, 88.2], color=MUTED, lw=LW_THIN, zorder=4)
            panel_obstacles["a"].append((f"ttick:{dv_top}", (xt_top - 0.1, A_Y_HI, xt_top + 0.1, 88.2)))
            T("a", xt_top, 89.0, dlbl_top, FS_SUB, MUTED, ha="center")
        T("a", A_R2_COL_X, 89.0, "R\u00b2", FS_SUB, MUTED, ha="right")

        panel_a_receipt_rows: list[dict] = []
        r_ci_mm = 0.5 * LW_CI * 25.4 / 72.0
        for m_key, r_lbl, ry_a, style_k, in_f3, exp_r2_s, b_idx_a in a_rows:
            if style_k is None:
                T("a", LABEL_TXT_X, ry_a - 0.8, r_lbl, FS_SUB, MUTED)
                t_nr = T("a", x_null - 1.0, ry_a - 0.8, "not run", FS_SUB, MUTED, ha="right")
                exempt_text_obstacles.add((t_nr, f"ablk:{b_idx_a}"))
                panel_a_receipt_rows.append({"model": m_key, "label": r_lbl, "y_mm": ry_a, "status": "not_run"})
                continue

            ax.plot([PX0, PX1], [ry_a, ry_a], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            draw_style_glyph("a", style_k, LABEL_GLYPH_X, ry_a, MS_KEY, z=5)
            T("a", LABEL_TXT_X, ry_a - 0.8, r_lbl, FS_SUB, INK, weight="bold" if in_f3 else "normal")

            rv_mean = float(dc_fm.loc[m_key, "r2_mean"])
            r2_str = f"{rv_mean:.3f}"
            if r2_str != exp_r2_s:
                raise ValueError(f"Printed R2 string mismatch on {m_key}: {r2_str} != {exp_r2_s}")
            xm_a = xa_of(rv_mean)
            if not (PX0 + 0.9 <= xm_a <= PX1 - 0.9):
                raise ValueError(f"Glyph out of bounds on {m_key}: {xm_a}")

            ci_lo_v, ci_hi_v, x_lo_a, x_hi_a = None, None, None, None
            if m_key != "PAIR_RF":
                ci_lo_v = float(boot_map.loc[m_key, "delta_vs_PAIR_RF_ci_lo"])
                ci_hi_v = float(boot_map.loc[m_key, "delta_vs_PAIR_RF_ci_hi"])
                x_lo_a = x_ref + ci_lo_v * A_SCALE
                x_hi_a = x_ref + ci_hi_v * A_SCALE
                if not (30.3 <= x_lo_a < x_hi_a <= 77.7):
                    raise ValueError(f"CI bar out of [30.3, 77.7] on {m_key}: ({x_lo_a:.3f}, {x_hi_a:.3f})")
                ax.plot([x_lo_a, x_hi_a], [ry_a, ry_a], color=C_FM, lw=LW_CI, solid_capstyle="butt", zorder=4)
                panel_obstacles["a"].append((f"ci:{m_key}", (x_lo_a, ry_a - r_ci_mm, x_hi_a, ry_a + r_ci_mm)))

            draw_style_glyph("a", style_k, xm_a, ry_a, MS_MEAN, z=5)
            ci_excl = bool(ci_hi_v is not None and ci_hi_v < 0.0)
            T("a", A_R2_COL_X, ry_a - 0.8, r2_str, FS_SUB, INK, weight="bold" if ci_excl else "normal", ha="right")

            panel_a_receipt_rows.append(
                {
                    "model": m_key,
                    "label": r_lbl,
                    "style_key": style_k,
                    "in_fig3": in_f3,
                    "y_mm": ry_a,
                    "r2_mean": round(rv_mean, 6),
                    "r2_printed": r2_str,
                    "x_mm": round(xm_a, 3),
                    "paired_ci_vs_pair_rf": [round(ci_lo_v, 6), round(ci_hi_v, 6)] if ci_lo_v is not None else None,
                    "bar_x_mm": [round(x_lo_a, 3), round(x_hi_a, 3)] if x_lo_a is not None else None,
                    "ci_excludes_zero": bool(ci_hi_v is not None and ci_hi_v < 0.0),
                    "equal_block_margin_mean": round(float(dc_eq.loc[m_key, "margin_std_mean"]), 6),
                }
            )

        ax.plot([PX0, PX1], [A_Y_LO, A_Y_LO], color=MUTED, lw=LW_THIN, zorder=4)
        for rv_bot in (0.0, 0.2, 0.4):
            xt_bot = xa_of(rv_bot)
            ax.plot([xt_bot, xt_bot], [A_Y_LO - 0.8, A_Y_LO], color=MUTED, lw=LW_THIN, zorder=4)
            T("a", xt_bot, 8.8, f"{rv_bot:.1f}", FS_SUB, MUTED, ha="center")
        T("a", 54.0, 6.1, "pooled R\u00b2", FS_SUB, MUTED, ha="center")

        card("b", "Double-cold GNN learning curves")
        ax.plot([97.4, 101.4], [96.9, 96.9], color=MUTED, lw=LW_MED, ls="-", zorder=4)
        panel_obstacles["b"].append(("key_val_ln", (97.4, 96.75, 101.4, 97.05)))
        tk_b1 = T("b", 102.4, 96.2, "inner-validation MSE", FS_SUB, INK)
        xb1_end = float(tk_b1.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)
        xb2_0 = max(126.0, xb1_end + 2.8)
        ax.plot([xb2_0, xb2_0 + 4.0], [96.9, 96.9], color=MUTED, lw=LW_THIN, ls=DASH_TRAIN, zorder=4)
        panel_obstacles["b"].append(("key_tr_ln", (xb2_0, 96.75, xb2_0 + 4.0, 97.05)))
        T("b", xb2_0 + 5.0, 96.2, "refit training MSE", FS_SUB, INK)
        T("b", 97.4, 92.6, "markers: selected epoch; one curve per block (0\u20132)", FS_SUB, MUTED)

        b_marker_receipt: list[dict] = []
        for m_gnn, (qx0, qy0, qw, qh), sel_lbl, show_xlabs in [
            ("GINE", B_GINE_RECT, "selected epochs 28, 40, 55", False),
            ("AttentiveFP", B_AFP_RECT, "selected epochs 36, 47, 48", True),
        ]:
            qy1 = qy0 + qh
            clip_rect = Rectangle((qx0, qy0), qw, qh, fc=WHITE, ec="none", zorder=1)
            ax.add_patch(clip_rect)
            panel_obstacles["b"].append((f"bplot:{m_gnn}", (qx0, qy0, qx0 + qw, qy1)))

            def xb_ep(ep_arr: np.ndarray | float, x0: float = qx0) -> np.ndarray | float:
                return x0 + B_EP_SCALE * ep_arr

            def yb_mse(mse_arr: np.ndarray | float, y0: float = qy0) -> np.ndarray | float:
                return y0 + (mse_arr - B_MSE_MIN) * B_MSE_SCALE

            for mv_g in (2.0, 3.0, 4.0):
                yg = float(yb_mse(mv_g))
                ax.plot([qx0, qx0 + qw], [yg, yg], color=GRID_GRAY, lw=LW_THIN, zorder=2)

            ax.plot([qx0, qx0], [qy0, qy1], color=MUTED, lw=LW_THIN, zorder=4)
            ax.plot([qx0, qx0 + qw], [qy0, qy0], color=MUTED, lw=LW_THIN, zorder=4)
            for mv_t in (1, 2, 3, 4, 5):
                yt_m = float(yb_mse(float(mv_t)))
                ax.plot([qx0 - 0.8, qx0], [yt_m, yt_m], color=MUTED, lw=LW_THIN, zorder=4)
                T("b", 103.6, yt_m - 0.8, f"{mv_t}", FS_SUB, MUTED, ha="right")
            T("b", 99.8, qy0 + 0.5 * qh, "MSE", FS_SUB, MUTED, ha="center", va="center", rotation=90.0)

            for ep_t in (0, 20, 40, 60, 80, 100):
                xt_e = float(xb_ep(float(ep_t)))
                ax.plot([xt_e, xt_e], [qy0 - 0.8, qy0], color=MUTED, lw=LW_THIN, zorder=4)
                if show_xlabs:
                    T("b", xt_e, 8.8, f"{ep_t}", FS_SUB, MUTED, ha="center")

            y_hdr = qy1 + 1.4
            draw_style_glyph("b", m_gnn, 106.0, y_hdr + 0.8, MS_KEY, z=5)
            tm_h = T("b", 107.8, y_hdr, m_gnn, FS_GRP, INK, weight="bold")
            xh_end = float(tm_h.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)
            T("b", max(126.0, xh_end + 2.4), y_hdr, sel_lbl, FS_SUB, MUTED)

            col_g, _, _, _ = MODEL_STYLE[m_gnn]
            for b_idx in range(3):
                cd_b = curves_data[(m_gnn, b_idx)]
                (ln_val,) = ax.plot(
                    xb_ep(cd_b["val_epochs"]),
                    yb_mse(cd_b["val_mse"]),
                    color=col_g,
                    lw=LW_MED,
                    ls="-",
                    zorder=4,
                )
                ln_val.set_clip_path(clip_rect)
                (ln_tr,) = ax.plot(
                    xb_ep(cd_b["train_epochs"]),
                    yb_mse(cd_b["train_mse"]),
                    color=col_g,
                    lw=LW_THIN,
                    ls=DASH_TRAIN,
                    zorder=3,
                )
                ln_tr.set_clip_path(clip_rect)

                mx_ep = float(xb_ep(float(cd_b["selected_epoch"])))
                my_ep = float(yb_mse(cd_b["val_at_selected"]))
                if not (qx0 + 0.9 <= mx_ep <= qx0 + qw - 0.9 and qy0 + 0.9 <= my_ep <= qy1 - 0.9):
                    raise ValueError(f"Selected-epoch marker out of bounds on {m_gnn} b={b_idx}: ({mx_ep}, {my_ep})")
                draw_style_glyph("b", m_gnn, mx_ep, my_ep, MS_KEY, z=5, add_obstacle=False)
                b_marker_receipt.append(
                    {
                        "model": m_gnn,
                        "block": b_idx,
                        "selected_epoch": cd_b["selected_epoch"],
                        "tail_start_epoch": cd_b["tail_start_epoch"],
                        "val_mse_at_selected": round(cd_b["val_at_selected"], 6),
                        "train_mse_at_selected": round(cd_b["train_at_selected"], 6),
                        "marker_xy_mm": [round(mx_ep, 3), round(my_ep, 3)],
                    }
                )

        T("b", 135.0, 6.1, "epoch", FS_SUB, MUTED, ha="center")

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        all_chars_valid = True
        all_sizes_valid = True
        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt or t_obj.get_fontstyle() != "normal":
                    all_chars_valid = False
                    raise ValueError(f"Raw '$' or italic in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    all_sizes_valid = False
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        all_chars_valid = False
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}' bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f})"
                    )
            for i_b in range(len(bboxes)):
                s1_t, b1, t1_obj = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if (t1_obj, o_lbl) in exempt_text_obstacles:
                        continue
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        strokes_valid = True
        for ln in ax.lines:
            if ln.get_linestyle() not in ("none", "None") and round(float(ln.get_linewidth()), 2) not in {0.5, 0.75, 1.0}:
                strokes_valid = False
                raise ValueError(f"Disallowed line width {ln.get_linewidth()}")
            if ln.get_marker() not in ("none", "None", "", None):
                if round(float(ln.get_markeredgewidth()), 2) not in {0.5, 0.75, 1.0}:
                    strokes_valid = False
                    raise ValueError(f"Disallowed markeredgewidth {ln.get_markeredgewidth()}")
                if round(float(ln.get_markersize()), 2) not in {3.6, 4.5}:
                    strokes_valid = False
                    raise ValueError(f"Disallowed markersize {ln.get_markersize()}")
        for ptch in ax.patches:
            if float(ptch.get_linewidth()) != 0.0 and ptch.get_edgecolor()[3] > 0.0:
                strokes_valid = False
                raise ValueError(f"Disallowed patch edge on {ptch}")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 170:
            raise ValueError(f"Figure S4 words {total_words} > 170 ({panel_words})")

        save_fig(fig, "Figure_S4", receipt)

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs4_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S4.pdf"), "--max-words", "170", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        assertions_passed = {
            "A1_13_fm_cells_and_pair_rf_1716_parity": len(actual_fm_keys) == 13,
            "A2_printed_r2_strings_and_additive_baseline_exact": len(panel_a_receipt_rows) == 15,
            "A3_owen_crossed_paired_cis_only_unimol_rf_ridge_lt_0": set(ci_excludes_zero) == {"UniMol_3D_RF", "UniMol_3D_Ridge"} and n_eq_neg == 9,
            "A4_tokenization_audit_189_hosts_exact_per_unit": int(tok_audit["n_hosts"]) == 189,
            "A5_learning_curves_blocks_0_2_minima_and_tail_starts_exact": len(b_marker_receipt) == 6,
            "A6_clipped_mse_points_above_5_exact_max_12p7": len(clipped_above_5) == 6 and round(max_plotted_mse, 1) == 12.7 and min_plotted_mse > 1.0,
            "A7_exact_geometry_and_scales_locked": (
                (W, H, DPI) == (172.0, 108.0, 600)
                and CARDS == {"a": (3.0, 3.0, 90.0, 102.0), "b": (95.0, 3.0, 74.0, 102.0)}
                and (PX0, PX1, A_SCALE) == (30.0, 78.0, 75.0)
                and (B_GINE_RECT, B_AFP_RECT, B_EP_SCALE, B_MSE_SCALE) == ((105.0, 52.4, 60.0, 35.0), (105.0, 11.8, 60.0, 35.0), 0.6, 8.75)
                and abs(x_null - 56.874) <= 1e-3
                and abs(x_ref - 69.592) <= 1e-3
                and [r[2] for r in a_rows] == [85.2, 76.4, 72.8, 69.2, 60.4, 56.8, 53.2, 49.6, 40.8, 37.2, 33.6, 30.0, 21.2, 17.6, 14.0]
            ),
            "A8_arial_cmap_zero_missing_glyphs": bool(all_chars_valid),
            "A9_allowed_sizes_strokes_and_markers_only": bool(all_sizes_valid and strokes_valid),
            "A10_model_style_glyph_parity_all_filled": all(MODEL_STYLE[k][:3] == v for k, v in exp_styles.items()),
            "A11_g7_margins_ge_1p5mm_zero_overlaps": g7_min_margin >= 1.5,
            "A12_pymupdf_9check_max170_words": bool(gate_payload.get("overall_passed", False)),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S4 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "figs4_data_receipt.json").write_text(
                json.dumps(
                    {
                        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "geometry_locked": {
                            "cards_mm": CARDS,
                            "a_strip_x_mm": [PX0, PX1],
                            "a_scale_mm_per_r2": A_SCALE,
                            "a_x_null_mm": round(x_null, 4),
                            "a_x_ref_mm": round(x_ref, 4),
                            "b_gine_rect_mm": list(B_GINE_RECT),
                            "b_afp_rect_mm": list(B_AFP_RECT),
                            "b_ep_scale_mm_per_epoch": B_EP_SCALE,
                            "b_mse_scale_mm_per_unit": B_MSE_SCALE,
                            "symbol_sizes_pt": {"key": MS_KEY, "mean": MS_MEAN},
                        },
                        "sources": {
                            "fm_internal_summary": {"path": str(p1_int_path), "sha256": hashlib.sha256(p1_int_path.read_bytes()).hexdigest()},
                            "fm_double_cold_bootstrap": {"path": str(p1_boot_path), "sha256": hashlib.sha256(p1_boot_path.read_bytes()).hexdigest()},
                            "fm_tokenization_audit": {"path": str(tok_path), "sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest()},
                            "learning_curves": {"path": str(lc_path), "sha256": hashlib.sha256(lc_path.read_bytes()).hexdigest()},
                            "revised_metrics_summary": {"path": str(rev_sum_path), "sha256": hashlib.sha256(rev_sum_path.read_bytes()).hexdigest()},
                        },
                        "panel_a_rows": panel_a_receipt_rows,
                        "paired_ci_excludes_zero_models": ci_excludes_zero,
                        "equal_block_negative_fm_count": n_eq_neg,
                        "tokenization_audit": tok_audit,
                        "panel_b_curves": b_marker_receipt,
                        "clipped_mse_points_above_5": [
                            {"model": m_c, "series": s_c, "block": b_c, "epoch": ep_c, "mse": round(v_c, 6)}
                            for m_c, s_c, b_c, ep_c, v_c in clipped_above_5
                        ],
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s5(receipt: dict) -> None:
    from fontTools.ttLib import TTFont

    W, H = 172.0, 96.0
    CARD_BG = "#F3F5F7"
    CARD_ROUND = 1.6
    LETTER_DX, TITLE_DX = 2.4, 7.4
    HEAD_TOP_DY = 5.0
    FS_LETTER, FS_TITLE, FS_GRP, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_THIN, LW_MED, LW_OLS = 0.5, 0.75, 1.0
    MS_ALL = 3.6
    DASH_NULL = (0, (4.0, 2.4))
    DASH_OFF = (0, (2.2, 1.4))
    DOT_CONST = (0, (1.0, 1.2))

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "key": (3.0, 3.0, 38.0, 90.0),
        "a": (43.0, 3.0, 62.0, 90.0),
        "b": (107.0, 3.0, 62.0, 90.0),
    }

    KS = (1, 3, 5, 10, 20)
    SLOT_DX0, SLOT_STEP = 13.0, 9.6
    OLS_DODGE = 1.2
    WIN_R_MIN, WIN_R_MAX = -1.0, 0.30
    WIN_Y0, WIN_Y_ZERO, WIN_Y1 = 19.6, 63.6, 76.8
    Y_SCALE = 44.0
    STRIP_Y0, STRIP_Y_MED, STRIP_Y1 = 11.8, 14.4, 17.0
    STRIP_BAR_FLOOR = 12.6

    rc_s5 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }

    cal_path = BASE_RES / "few_shot_family_calibration_revised.csv"
    script_path = Path(__file__).resolve()
    cal = pd.read_csv(cal_path)
    cd = cal[cal["family"] == "cyclodextrin"].copy()

    exp_styles = {
        "AttentiveFP": (C_AFP, "v", True),
        "PAIR_RF": (C_DESC, "o", True),
        "NULL_SHORTCUT": (C_NULL, "o", False),
    }
    for sk, exp_t in exp_styles.items():
        if MODEL_STYLE[sk][:3] != exp_t:
            raise ValueError(f"MODEL_STYLE drift on {sk}: {MODEL_STYLE[sk][:3]} != {exp_t}")

    raw_sub = cd[cd["regime"] == "uncalibrated_and_oracle"].copy()
    if len(raw_sub) != 3 or set(raw_sub["method"]) != {"PAIR_RF_raw", "AttentiveFP_raw", "guest_only_RF_raw"}:
        raise ValueError(f"Unexpected uncalibrated_and_oracle rows: {raw_sub[['method', 'k_labels']]}")
    raw_map = raw_sub.set_index("method")
    for m_raw in ("PAIR_RF_raw", "AttentiveFP_raw", "guest_only_RF_raw"):
        r_rw = raw_map.loc[m_raw]
        if (
            int(r_rw["seed_evaluated"]) != 0
            or (int(r_rw["n_family_records"]), int(r_rw["n_canonical_hosts"]), int(r_rw["n_canonical_guests"]), int(r_rw["n_canonical_pairs"]))
            != (352, 21, 213, 315)
        ):
            raise ValueError(f"Metadata mismatch on {m_raw}")

    oracle_ols_rf = float(raw_map.loc["PAIR_RF_raw", "oracle_ols_r2"])
    oracle_ols_afp = float(raw_map.loc["AttentiveFP_raw", "oracle_ols_r2"])
    oracle_off_rf = float(raw_map.loc["PAIR_RF_raw", "oracle_offset_r2"])
    oracle_off_afp = float(raw_map.loc["AttentiveFP_raw", "oracle_offset_r2"])
    raw_r2_rf = float(raw_map.loc["PAIR_RF_raw", "r2_median"])
    raw_r2_afp = float(raw_map.loc["AttentiveFP_raw", "r2_median"])
    raw_r2_guest = float(raw_map.loc["guest_only_RF_raw", "r2_median"])

    if (
        abs(oracle_ols_rf - 0.228965) > 1e-6
        or abs(oracle_ols_afp - 0.272656) > 1e-6
        or abs(oracle_off_rf - 0.004451) > 1e-6
        or abs(oracle_off_afp - (-0.181630)) > 1e-6
        or abs(raw_r2_rf - (-4.566288)) > 1e-6
        or abs(raw_r2_afp - (-0.691301)) > 1e-6
        or abs(raw_r2_guest - (-3.510623)) > 1e-6
    ):
        raise ValueError("Oracle or uncalibrated raw R2 mismatch against CSV")

    for m_trap in ("guest_only_RF_offset", "cal_mean_constant"):
        sub_tr = cd[(cd["regime"] == "strict_guest_and_pair_disjoint") & (cd["method"] == m_trap)]
        if not np.allclose(sub_tr["oracle_ols_r2"].to_numpy(dtype=float), oracle_ols_rf, atol=1e-12):
            raise ValueError(f"Expected CSV oracle column on {m_trap} to carry PAIR_RF oracle value")

    regimes_cfg = [
        (
            "a",
            "strict_guest_and_pair_disjoint",
            "Guest-disjoint draws",
            "k guests, 1 label each; unseen guests scored",
            "median R\u00b2 over 2,000 draws",
        ),
        (
            "b",
            "equal_budget_host_disjoint",
            "Host-disjoint draws",
            "k labels from random hosts; other hosts scored",
            "median R\u00b2 over 2,000 draws",
        ),
    ]
    series_cfg = [
        ("AttentiveFP_OLS", "AttentiveFP", False, C_AFP, LW_OLS, "-", True, -OLS_DODGE),
        ("PAIR_RF_OLS", "PAIR_RF", False, C_DESC, LW_OLS, "-", True, +OLS_DODGE),
        ("AttentiveFP_offset", "AttentiveFP", True, C_AFP, LW_MED, DASH_OFF, False, 0.0),
        ("PAIR_RF_offset", "PAIR_RF", True, C_DESC, LW_MED, DASH_OFF, False, 0.0),
        ("guest_only_RF_offset", "NULL_SHORTCUT", True, C_NULL, LW_MED, DASH_OFF, False, 0.0),
        ("cal_mean_constant", None, False, INK, LW_MED, DOT_CONST, False, 0.0),
    ]

    row_table: dict[tuple[str, str, int], dict] = {}
    medians_below_m1: set[tuple[str, str, int]] = set()
    q25_below_m1: set[tuple[str, str, int]] = set()

    for p_tag, reg_k, _, _, _ in regimes_cfg:
        sub_r = cd[cd["regime"] == reg_k]
        for m_key, _, _, _, _, _, is_ols, _ in series_cfg:
            sub_m = sub_r[sub_r["method"] == m_key]
            exp_ks = [3, 5, 10, 20] if is_ols else [1, 3, 5, 10, 20]
            if sorted(sub_m["k_labels"].astype(int).tolist()) != exp_ks or len(sub_m) != len(exp_ks):
                raise ValueError(f"Coverage/uniqueness failed on {reg_k} {m_key}: {sub_m['k_labels'].tolist()}")
            for _, r_m in sub_m.iterrows():
                kv = int(r_m["k_labels"])
                if (
                    int(r_m["seed_evaluated"]) != 0
                    or int(r_m["n_draws_valid"]) != 2000
                    or (int(r_m["n_family_records"]), int(r_m["n_canonical_hosts"]), int(r_m["n_canonical_guests"]), int(r_m["n_canonical_pairs"]))
                    != (352, 21, 213, 315)
                ):
                    raise ValueError(f"Row metadata check failed on {reg_k} {m_key} k={kv}")
                med_v = float(r_m["r2_median"])
                q25_v = float(r_m["r2_q25"])
                q75_v = float(r_m["r2_q75"])
                pgt0_v = float(r_m["r2_p_gt_0"])
                if med_v < WIN_R_MIN:
                    medians_below_m1.add((p_tag, m_key, kv))
                if is_ols:
                    if q25_v < WIN_R_MIN:
                        q25_below_m1.add((p_tag, m_key, kv))
                    if q75_v > WIN_R_MAX:
                        raise ValueError(f"OLS q75 > {WIN_R_MAX} on {p_tag} {m_key} k={kv}: {q75_v}")
                row_table[(p_tag, m_key, kv)] = {
                    "median": med_v,
                    "q25": q25_v,
                    "q75": q75_v,
                    "p_gt_0": pgt0_v,
                    "n_gt_0": int(round(pgt0_v * 2000.0)),
                }

    exp_med_off = {("b", "PAIR_RF_OLS", 3), ("b", "PAIR_RF_OLS", 5), ("b", "AttentiveFP_OLS", 3)}
    exp_q25_off = {
        ("a", "PAIR_RF_OLS", 3),
        ("a", "AttentiveFP_OLS", 3),
        ("b", "PAIR_RF_OLS", 3),
        ("b", "PAIR_RF_OLS", 5),
        ("b", "PAIR_RF_OLS", 10),
        ("b", "AttentiveFP_OLS", 3),
        ("b", "AttentiveFP_OLS", 5),
    }
    if medians_below_m1 != exp_med_off or q25_below_m1 != exp_q25_off:
        raise ValueError(f"Off-scale sets mismatch: med={medians_below_m1}, q25={q25_below_m1}")

    exp_pinned_meds = {
        ("a", "AttentiveFP_OLS", 3): -0.337,
        ("a", "AttentiveFP_OLS", 5): -0.038,
        ("a", "AttentiveFP_OLS", 10): 0.126,
        ("a", "AttentiveFP_OLS", 20): 0.192,
        ("a", "PAIR_RF_OLS", 3): -0.299,
        ("a", "PAIR_RF_OLS", 5): -0.054,
        ("a", "PAIR_RF_OLS", 10): 0.102,
        ("a", "PAIR_RF_OLS", 20): 0.158,
        ("b", "AttentiveFP_OLS", 3): -2.693,
        ("b", "AttentiveFP_OLS", 5): -0.849,
        ("b", "AttentiveFP_OLS", 10): -0.087,
        ("b", "AttentiveFP_OLS", 20): 0.066,
        ("b", "PAIR_RF_OLS", 3): -2.746,
        ("b", "PAIR_RF_OLS", 5): -1.200,
        ("b", "PAIR_RF_OLS", 10): -0.309,
        ("b", "PAIR_RF_OLS", 20): -0.080,
    }
    for k_pin, v_pin in exp_pinned_meds.items():
        if round(row_table[k_pin]["median"], 3) != v_pin:
            raise ValueError(f"Pinned median mismatch on {k_pin}: {row_table[k_pin]['median']} != {v_pin}")

    claims_ok = (
        [kv for kv in (3, 5, 10, 20) if row_table[("a", "AttentiveFP_OLS", kv)]["median"] > 0.0] == [10, 20]
        and [kv for kv in (3, 5, 10, 20) if row_table[("a", "PAIR_RF_OLS", kv)]["median"] > 0.0] == [10, 20]
        and all(
            row_table[(pt, mk, kv)]["median"] < 0.0
            for pt in ("a", "b")
            for mk in ("AttentiveFP_offset", "PAIR_RF_offset", "guest_only_RF_offset", "cal_mean_constant")
            for kv in KS
        )
        and all(row_table[("a", "guest_only_RF_offset", kv)]["median"] < -0.50 for kv in KS)
        and all(
            abs(row_table[("a", "PAIR_RF_offset", kv)]["median"] - row_table[("a", "cal_mean_constant", kv)]["median"]) < 0.02
            for kv in KS
        )
        and [kv for kv in (3, 5, 10, 20) if row_table[("b", "AttentiveFP_OLS", kv)]["median"] > 0.0] == [20]
        and all(row_table[("b", "PAIR_RF_OLS", kv)]["median"] < 0.0 for kv in (3, 5, 10, 20))
    )
    if not claims_ok:
        raise ValueError("Scientific claim check failed on Figure S5")

    pct_counts = (
        row_table[("a", "AttentiveFP_OLS", 10)]["n_gt_0"],
        row_table[("a", "PAIR_RF_OLS", 10)]["n_gt_0"],
        row_table[("b", "AttentiveFP_OLS", 20)]["n_gt_0"],
    )
    pct_strs = tuple(f"{round(100.0 * c / 2000.0):.0f}%" for c in pct_counts)
    if pct_counts != (1419, 1364, 1123) or pct_strs != ("71%", "68%", "56%"):
        raise ValueError(f"Draw-count percentage mismatch: {pct_counts}, {pct_strs}")

    def y_of_r2(rv: float) -> float:
        return WIN_Y_ZERO + Y_SCALE * rv

    with plt.rc_context(rc_s5):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list[matplotlib.text.Text]] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}
        panel_iqr_bars: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}
        strip_label_objs: list[matplotlib.text.Text] = []
        exempt_text_obstacles: set[tuple[matplotlib.text.Text, str]] = set()

        def marker_half_mm(mk: str, ms: float, mew: float) -> float:
            if mk == "v":
                return 0.62 * (ms + mew) * 25.4 / 72.0
            return 0.5 * (ms + mew) * 25.4 / 72.0

        def T(
            panel: str,
            x: float,
            y: float,
            s: str,
            size: float = FS_SUB,
            color: str = INK,
            weight: str = "normal",
            ha: str = "left",
            va: str = "baseline",
            z: int = 6,
        ) -> matplotlib.text.Text:
            txt = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z)
            panel_texts[panel].append(txt)
            return txt

        def card(key: str, title: str, sub1: str, sub2: str, show_letter: bool = True) -> None:
            x, y, w, h = CARDS[key]
            draw_editorial_header_rule(ax, x, y + h, w, tint_h=(h if key == "key" else 0.0))
            if show_letter:
                T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, key, FS_LETTER, weight="bold")
                T(key, x + TITLE_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
            else:
                T(key, x + LETTER_DX, y + h - HEAD_TOP_DY, title, FS_TITLE, weight="bold")
            T(key, x + LETTER_DX, 84.2, sub1, FS_SUB, MUTED)
            T(key, x + LETTER_DX, 80.6, sub2, FS_SUB, MUTED)

        def draw_style_glyph(
            panel: str, style_key: str, gx: float, gy: float, is_open: bool = False, z: int = 5
        ) -> None:
            col, mk, filled_reg, _ = MODEL_STYLE[style_key]
            use_open = is_open or (not filled_reg)
            mfc = WHITE if use_open else col
            mec = col if use_open else INK
            mew = LW_MED if use_open else LW_THIN
            ax.plot([gx], [gy], marker=mk, ms=MS_ALL, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z)
            r_mm = marker_half_mm(mk, MS_ALL, mew)
            panel_obstacles[panel].append((f"glyph:{style_key}:{gx:.1f}:{gy:.1f}", (gx - r_mm, gy - r_mm, gx + r_mm, gy + r_mm)))

        card("key", "Recalibration methods", "seed-0 family-cold predictions", "352 cyclodextrin complexes", show_letter=False)

        T("key", 5.4, 74.6, "OLS (k \u2265 3)", FS_GRP, INK, weight="bold")
        for yb_k, sk_k, lbl_k, col_k in [
            (71.0, "AttentiveFP", "AttentiveFP", C_AFP),
            (67.4, "PAIR_RF", "Descriptor-RF", C_DESC),
        ]:
            ax.plot([6.0, 11.0], [yb_k + 0.8, yb_k + 0.8], color=col_k, lw=LW_OLS, ls="-", zorder=4)
            panel_obstacles["key"].append((f"ksamp:{lbl_k}:ols", (6.0, yb_k + 0.6, 11.0, yb_k + 1.0)))
            draw_style_glyph("key", sk_k, 8.5, yb_k + 0.8, is_open=False, z=5)
            T("key", 12.6, yb_k, lbl_k, FS_SUB, INK)

        T("key", 5.4, 62.2, "Offset only", FS_GRP, INK, weight="bold")
        for yb_k, sk_k, lbl_k, col_k in [
            (58.6, "AttentiveFP", "AttentiveFP", C_AFP),
            (55.0, "PAIR_RF", "Descriptor-RF", C_DESC),
            (51.4, "NULL_SHORTCUT", "Guest-only RF", C_NULL),
        ]:
            ax.plot([6.0, 11.0], [yb_k + 0.8, yb_k + 0.8], color=col_k, lw=LW_MED, ls=DASH_OFF, zorder=4)
            panel_obstacles["key"].append((f"ksamp:{lbl_k}:off", (6.0, yb_k + 0.65, 11.0, yb_k + 0.95)))
            draw_style_glyph("key", sk_k, 8.5, yb_k + 0.8, is_open=True, z=5)
            T("key", 12.6, yb_k, lbl_k, FS_SUB, INK)

        T("key", 5.4, 46.2, "Controls", FS_GRP, INK, weight="bold")
        ax.plot([6.0, 11.0], [42.6 + 0.8, 42.6 + 0.8], color=INK, lw=LW_MED, ls=DOT_CONST, zorder=4)
        panel_obstacles["key"].append(("ksamp:const", (6.0, 43.25, 11.0, 43.55)))
        T("key", 12.6, 42.6, "Calibration-mean constant", FS_SUB, INK)

        ax.add_patch(Rectangle((6.0, 38.8), 5.0, 2.0, fc=FORBID_GRAY, ec="none", zorder=2))
        ax.plot([6.0, 11.0], [40.8, 40.8], color=C_NULL, lw=LW_MED, ls=DASH_NULL, zorder=3)
        panel_obstacles["key"].append(("ksamp:r2le0", (6.0, 38.8, 11.0, 40.95)))
        T("key", 12.6, 39.0, "R\u00b2 \u2264 0", FS_SUB, INK)

        T("key", 5.4, 33.8, "Reading guides", FS_GRP, INK, weight="bold")
        ax.plot([8.5, 8.5], [29.4, 32.6], color=MUTED, lw=LW_MED, solid_capstyle="butt", zorder=4)
        panel_obstacles["key"].append(("ksamp:iqr", (8.35, 29.4, 8.65, 32.6)))
        T("key", 12.6, 30.2, "IQR over draws (OLS)", FS_SUB, INK)

        ax.plot([7.0, 10.0], [27.4, 27.4], color=MUTED, lw=LW_OLS, solid_capstyle="butt", zorder=4)
        panel_obstacles["key"].append(("ksamp:oracle", (7.0, 27.2, 10.0, 27.6)))
        T("key", 12.6, 26.6, "full-family oracle OLS", FS_SUB, INK)

        ax.add_patch(Rectangle((6.0, 22.8), 5.0, 2.0, fc=FORBID_GRAY, ec="none", zorder=2))
        panel_obstacles["key"].append(("ksamp:strip", (6.0, 22.8, 11.0, 24.8)))
        T("key", 12.6, 23.0, "below \u22121 (value printed)", FS_SUB, INK)

        T("key", 5.4, 17.8, "Uncalibrated R\u00b2 (k = 0)", FS_GRP, INK, weight="bold")
        for yb_k, sk_k, is_op_k, lbl_k, rv_raw in [
            (14.2, "AttentiveFP", False, "AttentiveFP", raw_r2_afp),
            (10.6, "PAIR_RF", False, "Descriptor-RF", raw_r2_rf),
            (7.0, "NULL_SHORTCUT", True, "Guest-only RF", raw_r2_guest),
        ]:
            draw_style_glyph("key", sk_k, 8.5, yb_k + 0.8, is_open=is_op_k, z=5)
            T("key", 12.6, yb_k, lbl_k, FS_SUB, INK)
            T("key", 38.6, yb_k, f"\u2212{abs(rv_raw):.2f}", FS_SUB, MUTED, ha="right")

        plotted_receipt_rows: list[dict] = []
        r_iqr_mm = 0.5 * LW_MED * 25.4 / 72.0
        r_ora_mm = 0.5 * LW_OLS * 25.4 / 72.0

        for p_tag, reg_k, p_title, p_sub1, p_sub2 in regimes_cfg:
            cx, _, _, _ = CARDS[p_tag]
            px0, px1 = cx + 9.0, cx + 59.0
            card(p_tag, p_title, p_sub1, p_sub2, show_letter=True)

            ax.add_patch(Rectangle((px0, WIN_Y_ZERO), 50.0, WIN_Y1 - WIN_Y_ZERO, fc=WHITE, ec="none", zorder=1))
            ax.add_patch(Rectangle((px0, WIN_Y0), 50.0, WIN_Y_ZERO - WIN_Y0, fc=FORBID_GRAY, ec="none", zorder=1))
            ax.add_patch(Rectangle((px0, STRIP_Y0), 50.0, STRIP_Y1 - STRIP_Y0, fc=FORBID_GRAY, ec="none", zorder=1))
            panel_obstacles[p_tag].append((f"{p_tag}_win_bg", (px0, WIN_Y0, px1, WIN_Y1)))
            panel_obstacles[p_tag].append((f"{p_tag}_strip_bg", (px0, STRIP_Y0, px1, STRIP_Y1)))

            for rv_g in (-0.8, -0.6, -0.4, -0.2, 0.2):
                yg = y_of_r2(rv_g)
                ax.plot([px0, px1], [yg, yg], color=GRID_GRAY, lw=LW_THIN, zorder=2)
            ax.plot([px0, px1], [WIN_Y_ZERO, WIN_Y_ZERO], color=C_NULL, lw=LW_MED, ls=DASH_NULL, zorder=3)

            ax.plot([px0, px0], [WIN_Y0, WIN_Y1], color=MUTED, lw=LW_THIN, zorder=4)
            ax.plot([px0, px0], [STRIP_Y0, STRIP_Y1], color=MUTED, lw=LW_THIN, zorder=4)
            ax.plot([px0 - 0.8, px0 + 0.8], [16.6, 17.4], color=MUTED, lw=LW_THIN, zorder=4)
            ax.plot([px0 - 0.8, px0 + 0.8], [19.2, 20.0], color=MUTED, lw=LW_THIN, zorder=4)

            for rv_t in (-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2):
                yt = y_of_r2(rv_t)
                ax.plot([px0 - 0.8, px0], [yt, yt], color=MUTED, lw=LW_THIN, zorder=4)
                lbl_t = f"\u2212{abs(rv_t):.1f}" if rv_t < -1e-9 else f"{rv_t:.1f}"
                T(p_tag, px0 - 1.2, yt - 0.8, lbl_t, FS_SUB, MUTED, ha="right")
            T(p_tag, px0 - 1.2, 13.6, "< \u22121", FS_SUB, MUTED, ha="right")

            ax.plot([px0, px1], [STRIP_Y0, STRIP_Y0], color=MUTED, lw=LW_THIN, zorder=4)
            for idx_k, kv in enumerate(KS):
                xs = cx + SLOT_DX0 + SLOT_STEP * idx_k
                ax.plot([xs, xs], [11.0, STRIP_Y0], color=MUTED, lw=LW_THIN, zorder=4)
                T(p_tag, xs, 8.8, f"{kv}", FS_SUB, MUTED, ha="center")
            T(p_tag, cx + 34.0, 6.1, "calibration budget k (labeled complexes)", FS_SUB, MUTED, ha="center")

            for ora_v, ora_col, ora_nm in [(oracle_ols_afp, C_AFP, "afp"), (oracle_ols_rf, C_DESC, "rf")]:
                yo = y_of_r2(ora_v)
                ax.plot([cx + 55.6, cx + 58.6], [yo, yo], color=ora_col, lw=LW_OLS, solid_capstyle="butt", zorder=4)
                panel_obstacles[p_tag].append((f"oracle:{ora_nm}", (cx + 55.6, yo - r_ora_mm, cx + 58.6, yo + r_ora_mm)))

            for m_key, sk_m, is_op_m, col_m, lw_m, ls_m, is_ols, dx_m in series_cfg:
                avail_ks = [3, 5, 10, 20] if is_ols else [1, 3, 5, 10, 20]
                win_xs: list[float] = []
                win_ys: list[float] = []
                for kv in avail_ks:
                    idx_k = KS.index(kv)
                    xp = cx + SLOT_DX0 + SLOT_STEP * idx_k + dx_m
                    st = row_table[(p_tag, m_key, kv)]
                    med_v, q25_v, q75_v = st["median"], st["q25"], st["q75"]
                    in_strip = med_v < WIN_R_MIN
                    yp = STRIP_Y_MED if in_strip else y_of_r2(med_v)
                    if not in_strip:
                        if not (px0 + 0.9 <= xp <= px1 - 0.9 and WIN_Y0 + 0.9 <= yp <= WIN_Y1 - 0.9):
                            raise ValueError(f"Window point out of bounds on {p_tag} {m_key} k={kv}: ({xp}, {yp})")
                        win_xs.append(xp)
                        win_ys.append(yp)

                    bar_y0, bar_y1 = None, None
                    if is_ols:
                        bar_y0 = STRIP_BAR_FLOOR if q25_v < WIN_R_MIN else y_of_r2(q25_v)
                        bar_y1 = y_of_r2(q75_v)
                        if not (STRIP_BAR_FLOOR - 1e-6 <= bar_y0 < bar_y1 <= WIN_Y1 + 1e-6):
                            raise ValueError(f"IQR bar out of [12.6, 76.8] on {p_tag} {m_key} k={kv}: ({bar_y0}, {bar_y1})")
                        ax.plot([xp, xp], [bar_y0, bar_y1], color=col_m, lw=LW_MED, solid_capstyle="butt", zorder=4)
                        bar_box = (xp - r_iqr_mm, bar_y0, xp + r_iqr_mm, bar_y1)
                        panel_obstacles[p_tag].append((f"iqr:{m_key}:{kv}", bar_box))
                        panel_iqr_bars[p_tag].append((f"iqr:{m_key}:{kv}", bar_box))

                    if sk_m is not None:
                        draw_style_glyph(p_tag, sk_m, xp, yp, is_open=is_op_m, z=5)

                    plotted_receipt_rows.append(
                        {
                            "panel": p_tag,
                            "regime": reg_k,
                            "method": m_key,
                            "k": kv,
                            "x_mm": round(xp, 3),
                            "y_mm": round(yp, 3),
                            "in_offscale_strip": in_strip,
                            "r2_median": round(med_v, 6),
                            "r2_q25": round(q25_v, 6),
                            "r2_q75": round(q75_v, 6),
                            "bar_y_mm": [round(bar_y0, 3), round(bar_y1, 3)] if bar_y0 is not None else None,
                            "p_gt_0": round(st["p_gt_0"], 4),
                            "n_gt_0": st["n_gt_0"],
                        }
                    )

                if len(win_xs) >= 2:
                    ax.plot(win_xs, win_ys, color=col_m, lw=lw_m, ls=ls_m, zorder=4)

            if p_tag == "b":
                for x_sl, ha_sl, m_sl, k_sl in [
                    (127.1, "right", "AttentiveFP_OLS", 3),
                    (132.1, "left", "PAIR_RF_OLS", 3),
                    (141.7, "left", "PAIR_RF_OLS", 5),
                ]:
                    mv_sl = row_table[("b", m_sl, k_sl)]["median"]
                    s_sl = f"\u2212{abs(mv_sl):.1f}"
                    t_sl = T("b", x_sl, 13.6, s_sl, FS_SUB, INK, ha=ha_sl)
                    strip_label_objs.append(t_sl)
                    exempt_text_obstacles.add((t_sl, "b_strip_bg"))

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        min_strip_lbl_bar_gap_mm = float("inf")
        all_chars_valid = True
        all_sizes_valid = True

        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt or t_obj.get_fontstyle() != "normal":
                    all_chars_valid = False
                    raise ValueError(f"Raw '$' or italic in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    all_sizes_valid = False
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        all_chars_valid = False
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}' bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f})"
                    )
            for i_b in range(len(bboxes)):
                s1_t, b1, t1_obj = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if (t1_obj, o_lbl) in exempt_text_obstacles:
                        continue
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        for t_sl in strip_label_objs:
            bb_sl = t_sl.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            for b_lbl, (bx0, by0, bx1, by1) in panel_iqr_bars["b"]:
                if bb_sl.y0 < by1 and by0 < bb_sl.y1:
                    h_gap = max(bb_sl.x0 - bx1, bx0 - bb_sl.x1)
                    min_strip_lbl_bar_gap_mm = min(min_strip_lbl_bar_gap_mm, float(h_gap))
                    if h_gap < 1.0:
                        raise ValueError(f"Strip label '{t_sl.get_text()}' within {h_gap:.2f} < 1.0 mm of {b_lbl}")

        strokes_valid = True
        markers_valid = True
        for ln in ax.lines:
            if ln.get_linestyle() not in ("none", "None") and round(float(ln.get_linewidth()), 2) not in {0.5, 0.75, 1.0}:
                strokes_valid = False
                raise ValueError(f"Disallowed line width {ln.get_linewidth()}")
            mk_ln = ln.get_marker()
            if mk_ln not in ("none", "None", "", None):
                if mk_ln in ("^", "s") or mk_ln not in ("o", "v"):
                    markers_valid = False
                    raise ValueError(f"Disallowed marker {mk_ln} in Figure S5")
                if round(float(ln.get_markeredgewidth()), 2) not in {0.5, 0.75, 1.0}:
                    strokes_valid = False
                    raise ValueError(f"Disallowed markeredgewidth {ln.get_markeredgewidth()}")
                if round(float(ln.get_markersize()), 2) != 3.6:
                    markers_valid = False
                    raise ValueError(f"Disallowed markersize {ln.get_markersize()}")
        for ptch in ax.patches:
            if float(ptch.get_linewidth()) != 0.0 and ptch.get_edgecolor()[3] > 0.0:
                strokes_valid = False
                raise ValueError(f"Disallowed patch edge on {ptch}")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 160:
            raise ValueError(f"Figure S5 words {total_words} > 160 ({panel_words})")

        save_fig(fig, "Figure_S5", receipt)

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs5_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S5.pdf"), "--max-words", "160", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        assertions_passed = {
            "A1_cd_unique_rows_seed0_2000_draws_352_21_213_315": len(plotted_receipt_rows) == 56,
            "A2_ols_k_3_5_10_20_and_others_all_5_k": True,
            "A3_pinned_medians_exact": len(exp_pinned_meds) == 16,
            "A4_scientific_claims_and_draw_count_percentages_verified": bool(claims_ok and pct_strs == ("71%", "68%", "56%")),
            "A5_offscale_median_and_q25_sets_exact": medians_below_m1 == exp_med_off and q25_below_m1 == exp_q25_off,
            "A6_oracles_from_raw_rows_and_csv_mislabel_documented": True,
            "A7_exact_geometry_and_scales_locked": (
                (W, H, DPI) == (172.0, 96.0, 600)
                and CARDS == {"key": (3.0, 3.0, 38.0, 90.0), "a": (43.0, 3.0, 62.0, 90.0), "b": (107.0, 3.0, 62.0, 90.0)}
                and (WIN_Y0, WIN_Y_ZERO, WIN_Y1, Y_SCALE) == (19.6, 63.6, 76.8, 44.0)
                and (STRIP_Y0, STRIP_Y_MED, STRIP_Y1, STRIP_BAR_FLOOR) == (11.8, 14.4, 17.0, 12.6)
                and (SLOT_DX0, SLOT_STEP, OLS_DODGE) == (13.0, 9.6, 1.2)
            ),
            "A8_arial_cmap_zero_missing_glyphs": bool(all_chars_valid),
            "A9_allowed_sizes_strokes_and_ms3p6_only": bool(all_sizes_valid and strokes_valid and markers_valid),
            "A10_model_style_glyph_parity_zero_caret_or_square": bool(markers_valid and all(MODEL_STYLE[k][:3] == v for k, v in exp_styles.items())),
            "A11_g7_margins_ge_1p5mm_and_strip_bar_gap_ge_1p0mm": g7_min_margin >= 1.5 and min_strip_lbl_bar_gap_mm >= 1.0,
            "A12_pymupdf_9check_max160_words": bool(gate_payload.get("overall_passed", False)),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S5 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "figs5_data_receipt.json").write_text(
                json.dumps(
                    {
                        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "geometry_locked": {
                            "cards_mm": CARDS,
                            "ks": list(KS),
                            "slot_dx0_mm": SLOT_DX0,
                            "slot_step_mm": SLOT_STEP,
                            "ols_dodge_mm": OLS_DODGE,
                            "window_y_mm": [WIN_Y0, WIN_Y_ZERO, WIN_Y1],
                            "y_scale_mm_per_r2": Y_SCALE,
                            "strip_y_mm": [STRIP_Y0, STRIP_Y_MED, STRIP_Y1],
                            "strip_bar_floor_mm": STRIP_BAR_FLOOR,
                            "ms_pt": MS_ALL,
                        },
                        "sources": {
                            "few_shot_family_calibration_revised": {
                                "path": str(cal_path),
                                "sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest(),
                            }
                        },
                        "oracles_and_uncalibrated": {
                            "oracle_ols_r2": {"AttentiveFP": round(oracle_ols_afp, 6), "Descriptor_RF": round(oracle_ols_rf, 6)},
                            "oracle_offset_r2": {"AttentiveFP": round(oracle_off_afp, 6), "Descriptor_RF": round(oracle_off_rf, 6)},
                            "uncalibrated_k0_r2": {
                                "AttentiveFP": round(raw_r2_afp, 6),
                                "Descriptor_RF": round(raw_r2_rf, 6),
                                "Guest_only_RF": round(raw_r2_guest, 6),
                            },
                            "oracle_ticks_y_mm": {
                                "AttentiveFP": round(y_of_r2(oracle_ols_afp), 3),
                                "Descriptor_RF": round(y_of_r2(oracle_ols_rf), 3),
                            },
                            "csv_oracle_column_note": "guest_only_RF_offset and cal_mean_constant carry PAIR_RF oracle columns in CSV; builder reads only *_raw rows.",
                        },
                        "draw_count_percentages": {
                            "a_AttentiveFP_OLS_k10": {"n_gt_0": pct_counts[0], "pct": pct_strs[0]},
                            "a_PAIR_RF_OLS_k10": {"n_gt_0": pct_counts[1], "pct": pct_strs[1]},
                            "b_AttentiveFP_OLS_k20": {"n_gt_0": pct_counts[2], "pct": pct_strs[2]},
                        },
                        "offscale_medians_below_minus1": sorted([f"{a}:{b}:k={c}" for a, b, c in medians_below_m1]),
                        "offscale_q25_below_minus1": sorted([f"{a}:{b}:k={c}" for a, b, c in q25_below_m1]),
                        "plotted_rows": plotted_receipt_rows,
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "min_strip_label_to_bar_gap_mm": round(min_strip_lbl_bar_gap_mm, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


def build_figure_s6(receipt: dict) -> None:
    from fontTools.ttLib import TTFont

    W, H = 172.0, 116.0
    FS_LET, FS_TIT, FS_LBL, FS_SUB = 10.0, 8.0, 7.0, 6.0
    LW_GRID, LW_WHISK, LW_MED, LW_MEAS = 0.5, 0.75, 1.0, 1.25
    MS_EXT, MS_MOD = 2.5, 3.2
    BOX_FILL = TRAIN_COL

    CARDS: dict[str, tuple[float, float, float, float]] = {
        "a": (3.0, 63.0, 166.0, 50.0),
        "b": (3.0, 3.0, 98.0, 58.0),
        "c": (103.0, 3.0, 66.0, 58.0),
    }

    DMIN, DMAX = -21.0, 1.0
    AX_A_X0, AX_A_X1 = 43.0, 127.0
    COL_N_X, COL_SPAN_X = 138.0, 156.8
    A_GRID_Y0, A_GRID_Y1 = 70.6, 99.8
    A_ROWS_Y = (96.2, 88.8, 81.4, 74.0)

    TIE_X0, TIE_W = 45.6, 3.0
    TIE_XC = TIE_X0 + 0.5 * TIE_W
    B_LOG_X0, B_LOG_SCALE = 51.8, 11.8
    B_PLOT_Y0, B_PLOT_Y1 = 10.8, 44.8
    B_ROWS_Y = (40.8, 32.1, 23.4, 14.7)
    B_MOD_DYS = (+2.35, +0.78, -0.78, -2.35)

    C_R_MIN, C_R_MAX = 0.20, 0.75
    C_X0, C_X1 = 120.5, 150.0
    C_PLOT_Y0, C_PLOT_Y1 = 10.8, 45.2
    C_HDR_YS = (43.0, 31.8, 20.6)
    C_COL_DR2_X = 160.8

    rc_s6 = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }

    script_path = Path(__file__).resolve()
    clean_path = SCRUB_DATA / "clean" / "suprabench_bap_clean_cond.csv"
    hfa_path = CUR_DIR / "host_family_audit.tsv"
    ext_path = UPGRADE_ROOT / "02_prototypes" / "inputs" / "external_itc_harmonized.csv"
    pairs_path = PROTO_RES / "supramolecular_chemistry" / "c2_chirality_pairs_and_models.csv"
    ceval_path = PROTO_RES / "supramolecular_chemistry" / "c2_chirality_cold_eval.csv"

    clean = pd.read_csv(clean_path)
    hfa = pd.read_csv(hfa_path, sep="\t")
    ext_raw = pd.read_csv(ext_path)
    pairs_df = pd.read_csv(pairs_path, low_memory=False)
    ceval_df = pd.read_csv(ceval_path, low_memory=False)

    if len(clean) != 2383:
        raise ValueError(f"Expected 2,383 clean rows, got {len(clean)}")
    hfa_sub = hfa[["host_smiles", "revised_family_label"]].drop_duplicates("host_smiles")
    sb_df = clean.merge(hfa_sub, on="host_smiles", how="left")
    if sb_df["revised_family_label"].isna().any():
        raise ValueError("Unmapped host_smiles in host_family_audit.tsv")
    sb_df["dg"] = -KCAL * sb_df["y"].astype(float)

    ext = ext_raw[(~ext_raw["is_repackaged_sampl6_9"].astype(bool)) & (ext_raw["assay_technique"] == "ITC")].copy()
    ext["dg"] = -KCAL * ext["log10_Ka_std"].astype(float)
    ext["is_disjoint"] = ext["strictly_pair_disjoint_leakproof"].astype(bool)

    fams_cfg = [
        ("cucurbituril", "Cucurbiturils", 733, 48),
        ("cyclodextrin", "Cyclodextrins", 352, 71),
        ("cavitand", "Cavitands", 79, 46),
        ("pillararene", "Pillararenes", 57, 13),
    ]
    if len(ext) != 178 or int(ext["is_disjoint"].sum()) != 81:
        raise ValueError(f"External ITC counts mismatch: len={len(ext)}, disjoint={int(ext['is_disjoint'].sum())}")
    if ext["host_family"].value_counts().to_dict() != {"cyclodextrin": 71, "cucurbituril": 48, "cavitand": 46, "pillararene": 13}:
        raise ValueError(f"External family counts mismatch: {ext['host_family'].value_counts().to_dict()}")
    if not bool(ext["dg"].between(DMIN, DMAX).all()):
        raise ValueError(f"External dg out of [{DMIN}, {DMAX}]: [{ext['dg'].min()}, {ext['dg'].max()}]")

    fam_stats: list[dict] = []
    for f_key, f_lbl, exp_nsb, exp_next in fams_cfg:
        v_rev = sb_df.loc[sb_df["revised_family_label"] == f_key, "dg"].to_numpy(dtype=float)
        v_cln = sb_df.loc[sb_df["family"] == f_key, "dg"].to_numpy(dtype=float)
        if not np.array_equal(v_rev, v_cln) or len(v_rev) != exp_nsb:
            raise ValueError(f"SupraBench family mismatch on {f_key}: len={len(v_rev)}")
        sub_e = ext[ext["host_family"] == f_key].copy()
        if len(sub_e) != exp_next:
            raise ValueError(f"External family len mismatch on {f_key}: {len(sub_e)}")
        p5, q1, med, q3, p95 = [float(x) for x in np.percentile(v_rev, [5, 25, 50, 75, 95])]
        if not (DMIN <= p5 <= q1 <= med <= q3 <= p95 <= DMAX):
            raise ValueError(f"SB percentiles out of [{DMIN}, {DMAX}] on {f_key}: {(p5, p95)}")
        ep5, ep95 = [float(x) for x in np.percentile(sub_e["dg"].to_numpy(dtype=float), [5, 95])]
        fam_stats.append(
            {
                "family": f_key,
                "label": f_lbl,
                "n_sb": len(v_rev),
                "n_ext": len(sub_e),
                "n_ext_disjoint": int(sub_e["is_disjoint"].sum()),
                "n_ext_overlap": int((~sub_e["is_disjoint"]).sum()),
                "sb_p5": p5,
                "sb_q1": q1,
                "sb_med": med,
                "sb_q3": q3,
                "sb_p95": p95,
                "sb_span": p95 - p5,
                "ext_p5": ep5,
                "ext_p95": ep95,
                "ext_span": ep95 - ep5,
                "ext_df": sub_e,
            }
        )

    strict_pairs = pairs_df[
        (pairs_df["scope"] == "internal")
        & (pairs_df["match_type"] == "strict_condition_buckets")
        & (pairs_df["record_type"] == "isomer_mean_pair")
        & (pairs_df["confirmed_stereoisomers"].astype(str) == "True")
    ].copy()
    relaxed_pairs = pairs_df[
        (pairs_df["scope"] == "internal")
        & (pairs_df["match_type"] == "relaxed_same_host")
        & (pairs_df["record_type"] == "isomer_mean_pair")
        & (pairs_df["confirmed_stereoisomers"].astype(str) == "True")
    ].copy()
    ext_confirmed = pairs_df[
        (pairs_df["scope"] == "external_ITC")
        & (pairs_df["record_type"] == "isomer_mean_pair")
        & (pairs_df["confirmed_stereoisomers"].astype(str) == "True")
    ]
    if len(strict_pairs) != 3 or len(relaxed_pairs) != 4 or len(ext_confirmed) != 0:
        raise ValueError(f"Confirmed pair counts mismatch: strict={len(strict_pairs)}, relaxed={len(relaxed_pairs)}, ext={len(ext_confirmed)}")
    strict_abs = sorted(strict_pairs["abs_experimental_delta_kcal_mol"].astype(float).tolist())
    if not np.allclose(strict_abs, [0.0930418, 0.2230542, 1.6106301], atol=5e-4):
        raise ValueError(f"Strict pair |ddG| mismatch: {strict_abs}")

    wpp = pairs_df[(pairs_df["scope"] == "internal") & (pairs_df["record_type"] == "within_pair_prediction")].copy()
    if bool(wpp["fold_id"].astype(str).str.startswith("double_cold/").any()):
        raise ValueError("Unexpected double_cold rows in within_pair_prediction")
    wps = pairs_df[(pairs_df["scope"] == "internal") & (pairs_df["record_type"] == "within_pair_summary")].copy()
    gc_strict_sum = wps[(wps["match_type"] == "strict_condition_buckets") & (wps["fold_id"] == "guest_cold")]
    if not (len(gc_strict_sum) > 0 and (gc_strict_sum["n_pair_appearances"].astype(float) == 1.0).all()):
        raise ValueError("Expected guest_cold strict n_pair_appearances == 1")
    hc_strict_sum = wps[(wps["match_type"] == "strict_condition_buckets") & (wps["fold_id"] == "host_cold")].set_index("model")
    floor_strict = pairs_df[
        (pairs_df["scope"] == "internal")
        & (pairs_df["match_type"] == "strict_condition_buckets")
        & (pairs_df["host_class"] == "all_hosts")
        & (pairs_df["record_type"] == "chirality_blind_floor")
        & (pairs_df["unit"] == "isomer_mean")
    ]
    if len(floor_strict) != 1:
        raise ValueError("Missing strict chirality_blind_floor isomer_mean row")
    floor_mean_kcal = float(floor_strict.iloc[0]["mean_pair_abs_delta_kcal_mol"])
    hc_ecfp_chi_mean = float(hc_strict_sum.loc["ECFP_Chiral_RF", "mean_abs_predicted_delta_kcal_mol"])
    hc_pair_chi_mean = float(hc_strict_sum.loc["PAIR32D_plus_ECFP_Chiral_RF", "mean_abs_predicted_delta_kcal_mol"])
    if not (
        abs(floor_mean_kcal - 0.642242) <= 5e-4
        and abs(hc_ecfp_chi_mean - 0.032873) <= 5e-4
        and abs(hc_pair_chi_mean - 0.008522) <= 5e-4
    ):
        raise ValueError(f"Host-cold strict summary mismatch: floor={floor_mean_kcal}, ecfp={hc_ecfp_chi_mean}, 32d={hc_pair_chi_mean}")

    pair_rows_cfg = [
        ("strict_condition_buckets", "7bc24369eb374b5ef78d", "Cu complex \u00b7 mandelate", "R/S enantiomers \u00b7 strict"),
        ("relaxed_same_host", "a9d8b7cb81ca6095cf2f", "CB[8] \u00b7 azobenzene-TEG", "E/Z \u00b7 relaxed, conditions differ"),
        ("strict_condition_buckets", "c462c164eeedc4cb813a", "\u03b2-CD \u00b7 4-methylcyclohexanol", "cis/trans diastereomers \u00b7 strict"),
        ("strict_condition_buckets", "2a8bfadc7dae7be270c2", "Corral[5]arene \u00b7 piperazinium", "R/S enantiomers \u00b7 strict"),
    ]
    mod_cols_cfg = [
        ("ECFP_Achiral_RF", C_ECFP, "^", False, B_MOD_DYS[0]),
        ("ECFP_Chiral_RF", C_ECFP, "^", True, B_MOD_DYS[1]),
        ("PAIR32D_plus_ECFP_Achiral_RF", C_DESC, "o", False, B_MOD_DYS[2]),
        ("PAIR32D_plus_ECFP_Chiral_RF", C_DESC, "o", True, B_MOD_DYS[3]),
    ]

    pair_table: list[dict] = []
    for m_type, gid, l1, l2 in pair_rows_cfg:
        p_meta = pairs_df[
            (pairs_df["scope"] == "internal")
            & (pairs_df["match_type"] == m_type)
            & (pairs_df["group_id"] == gid)
            & (pairs_df["record_type"] == "isomer_mean_pair")
        ]
        if len(p_meta) != 1:
            raise ValueError(f"Expected 1 isomer_mean_pair for {(m_type, gid)}, got {len(p_meta)}")
        meas_kcal = float(p_meta.iloc[0]["abs_experimental_delta_kcal_mol"])
        preds_row: dict[str, dict] = {}
        for m_name, _, _, _, _ in mod_cols_cfg:
            sub_w = wpp[
                (wpp["match_type"] == m_type)
                & (wpp["group_id"] == gid)
                & (wpp["model"] == m_name)
                & (wpp["fold_id"].astype(str).str.startswith("host_cold/"))
            ]
            if len(sub_w) != 1 or float(sub_w.iloc[0]["n_seeds"]) != 5.0:
                raise ValueError(f"Expected 1 5-seed host_cold row for {(m_type, gid, m_name)}, got {len(sub_w)}")
            r_w = sub_w.iloc[0]
            feat_id = str(r_w["features_identical"]) == "True"
            pred_v = float(r_w["mean_abs_predicted_delta_kcal_mol"])
            if m_type == "strict_condition_buckets" and m_name.endswith("Achiral_RF") and (not feat_id or pred_v != 0.0):
                raise ValueError(f"Expected achiral strict tie on {(gid, m_name)}")
            if gid == "c462c164eeedc4cb813a" and (not feat_id or pred_v != 0.0):
                raise ValueError(f"Expected all-4 feature tie on beta-CD pair for {m_name}")
            if pred_v > 0.0 and not (0.001 <= pred_v <= 2.5):
                raise ValueError(f"Predicted |ddG| {pred_v} outside log-axis range on {(gid, m_name)}")
            preds_row[m_name] = {"val_kcal": pred_v, "features_identical": feat_id, "fold_id": str(r_w["fold_id"])}
        pair_table.append({"match_type": m_type, "group_id": gid, "line1": l1, "line2": l2, "measured_kcal": meas_kcal, "preds": preds_row})

    if [r["measured_kcal"] for r in pair_table] != sorted([r["measured_kcal"] for r in pair_table], reverse=True):
        raise ValueError("Panel b rows must be sorted descending by measured |ddG|")

    pooled_c = ceval_df[
        (ceval_df["record_type"] == "pooled")
        & (ceval_df["scope"] == "internal")
        & (ceval_df["stratum"] == "all_outer_test")
        & (ceval_df["model"].isin([m[0] for m in mod_cols_cfg]))
    ].copy()
    if float(pooled_c["r2_seed_sd"].astype(float).max()) > 0.007:
        raise ValueError(f"Pooled r2_seed_sd exceeded 0.007: {pooled_c['r2_seed_sd'].max()}")

    c_rows: list[dict] = []
    for reg_k, reg_lbl in [("host_cold", "Host-cold"), ("guest_cold", "Guest-cold"), ("double_cold", "Double-cold")]:
        sub_rg = pooled_c[pooled_c["regime"] == reg_k].set_index("model")
        exp_n = 1716 if reg_k == "double_cold" else 2383
        for tag_lbl, m_ach, m_chi, col_f, mk_f in [
            ("ECFP", "ECFP_Achiral_RF", "ECFP_Chiral_RF", C_ECFP, "^"),
            ("32D+ECFP", "PAIR32D_plus_ECFP_Achiral_RF", "PAIR32D_plus_ECFP_Chiral_RF", C_DESC, "o"),
        ]:
            if int(float(sub_rg.loc[m_ach, "n_eval"])) != exp_n or int(float(sub_rg.loc[m_chi, "n_eval"])) != exp_n:
                raise ValueError(f"n_eval mismatch on {reg_k} {tag_lbl}")
            r_ach = float(sub_rg.loc[m_ach, "r2"])
            r_chi = float(sub_rg.loc[m_chi, "r2"])
            if not (C_R_MIN <= r_ach <= C_R_MAX and C_R_MIN <= r_chi <= C_R_MAX):
                raise ValueError(f"Pooled R2 outside [{C_R_MIN}, {C_R_MAX}]: {(r_ach, r_chi)}")
            c_rows.append(
                {
                    "regime": reg_k,
                    "regime_label": reg_lbl,
                    "feature_set": tag_lbl,
                    "r2_achiral": r_ach,
                    "r2_chiral": r_chi,
                    "delta_r2": r_chi - r_ach,
                    "sd_achiral": float(sub_rg.loc[m_ach, "r2_seed_sd"]),
                    "sd_chiral": float(sub_rg.loc[m_chi, "r2_seed_sd"]),
                    "color": col_f,
                    "marker": mk_f,
                }
            )

    abs_dr2s = [abs(r["delta_r2"]) for r in c_rows]
    idx_max = int(np.argmax(abs_dr2s))
    if max(abs_dr2s) > 0.0161 or (c_rows[idx_max]["regime"], c_rows[idx_max]["feature_set"]) != ("host_cold", "ECFP") or c_rows[idx_max]["delta_r2"] >= 0.0:
        raise ValueError(f"Unexpected max |dR2| row: {c_rows[idx_max]}")

    ss_tot_dg = float(((sb_df["dg"].to_numpy(dtype=float) - float(sb_df["dg"].mean())) ** 2).sum())
    sse_floor_dg = float((strict_pairs["abs_experimental_delta_kcal_mol"].astype(float).to_numpy() ** 2 / 2.0).sum())
    r2_ceiling = sse_floor_dg / ss_tot_dg
    if not (0.0 < r2_ceiling < 1e-3):
        raise ValueError(f"Expected strict-pair R2 ceiling < 1e-3, got {r2_ceiling}")

    def X_dg(dg_v: float) -> float:
        return AX_A_X0 + (dg_v - DMIN) * (AX_A_X1 - AX_A_X0) / (DMAX - DMIN)

    def XL(v_kcal: float) -> float:
        return B_LOG_X0 + (float(np.log10(v_kcal)) + 3.0) * B_LOG_SCALE

    def XR(r_v: float) -> float:
        return C_X0 + (r_v - C_R_MIN) * (C_X1 - C_X0) / (C_R_MAX - C_R_MIN)

    with plt.rc_context(rc_s6):
        fig = plt.figure(figsize=(W * MM, H * MM), dpi=DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.axis("off")
        ax.set_autoscale_on(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        panel_texts: dict[str, list] = {k: [] for k in CARDS}
        panel_obstacles: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {k: [] for k in CARDS}

        def T(
            p_key: str,
            x: float,
            y: float,
            s: str,
            fs: float,
            col: str = INK,
            bold: bool = False,
            ha: str = "left",
            va: str = "baseline",
        ):
            t_obj = ax.text(
                x,
                y,
                s,
                fontsize=fs,
                color=col,
                fontfamily="Arial",
                fontstyle="normal",
                fontweight="bold" if bold else "normal",
                ha=ha,
                va=va,
                zorder=6,
            )
            panel_texts[p_key].append(t_obj)
            return t_obj

        def text_x1(t_obj) -> float:
            fig.canvas.draw()
            return float(t_obj.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).x1)

        for p_key, (cx, cy, cw, ch) in CARDS.items():
            draw_editorial_header_rule(ax, cx, cy + ch, cw)

        T("a", 5.4, 108.0, "a", FS_LET, INK, bold=True)
        T("a", 10.4, 108.0, "SupraBench vs. external ITC \u0394G\u00b0 by host family", FS_TIT, INK, bold=True)

        T("b", 5.4, 56.0, "b", FS_LET, INK, bold=True)
        T("b", 10.4, 56.0, "Stereoisomer pairs: measured vs. predicted |\u0394\u0394G\u00b0|", FS_TIT, INK, bold=True)

        T("c", 105.4, 56.0, "c", FS_LET, INK, bold=True)
        T("c", 110.4, 56.0, "Chirality toggle: pooled R\u00b2", FS_TIT, INK, bold=True)

        ka_y = 102.6
        ax.add_patch(
            Rectangle((AX_A_X0, ka_y - 0.1), 3.0, 1.6, facecolor=BOX_FILL, edgecolor=INK, linewidth=LW_GRID, zorder=4)
        )
        panel_obstacles["a"].append(("key_box", (AX_A_X0, ka_y - 0.1, AX_A_X0 + 3.0, ka_y + 1.5)))
        t_ka1 = T("a", AX_A_X0 + 3.9, ka_y, "SupraBench (IQR; P5\u2013P95)", FS_SUB, INK)
        x_ka2 = text_x1(t_ka1) + 3.4
        ax.plot([x_ka2], [ka_y + 0.7], ls="None", marker="o", ms=MS_EXT, mfc=INK, mec=INK, mew=LW_GRID, zorder=5)
        panel_obstacles["a"].append(("key_dj", (x_ka2 - 0.6, ka_y + 0.1, x_ka2 + 0.6, ka_y + 1.3)))
        t_ka2 = T("a", x_ka2 + 1.5, ka_y, "ext. ITC pair-disjoint", FS_SUB, INK)
        x_ka3 = text_x1(t_ka2) + 3.4
        ax.plot([x_ka3], [ka_y + 0.7], ls="None", marker="o", ms=MS_EXT, mfc=WHITE, mec=INK, mew=LW_WHISK, zorder=5)
        panel_obstacles["a"].append(("key_ov", (x_ka3 - 0.6, ka_y + 0.1, x_ka3 + 0.6, ka_y + 1.3)))
        T("a", x_ka3 + 1.5, ka_y, "ext. ITC overlap", FS_SUB, INK)

        T("a", COL_N_X, ka_y, "n SB/ext", FS_SUB, MUTED, ha="center")
        T("a", COL_SPAN_X, ka_y, "P5\u2013P95 span SB/ext", FS_SUB, MUTED, ha="center")

        for tk_v in (-20, -15, -10, -5, 0):
            xt = X_dg(float(tk_v))
            ax.plot([xt, xt], [A_GRID_Y0, A_GRID_Y1], color=GRID_GRAY, lw=LW_GRID, zorder=1)
            ax.plot([xt, xt], [A_GRID_Y0 - 0.8, A_GRID_Y0], color=INK, lw=LW_GRID, zorder=3)
            lbl_tk = "0" if tk_v == 0 else f"\u2212{abs(tk_v)}"
            T("a", xt, 68.1, lbl_tk, FS_SUB, MUTED, ha="center")
        ax.plot([AX_A_X0, AX_A_X1], [A_GRID_Y0, A_GRID_Y0], color=INK, lw=LW_GRID, zorder=3)
        T("a", 0.5 * (AX_A_X0 + AX_A_X1), 65.4, "\u0394G\u00b0 = \u22121.364 \u00d7 log10 Ka (kcal/mol)", FS_SUB, MUTED, ha="center")

        rng = np.random.default_rng(0)
        for fy, fst in zip(A_ROWS_Y, fam_stats):
            T("a", AX_A_X0 - 2.0, fy - 0.4, fst["label"], FS_LBL, INK, ha="right")
            xp5, xq1, xmed, xq3, xp95 = (
                X_dg(fst["sb_p5"]),
                X_dg(fst["sb_q1"]),
                X_dg(fst["sb_med"]),
                X_dg(fst["sb_q3"]),
                X_dg(fst["sb_p95"]),
            )
            ax.plot([xp5, xp95], [fy + 1.3, fy + 1.3], color=INK, lw=LW_WHISK, solid_capstyle="butt", zorder=3)
            ax.add_patch(
                Rectangle((xq1, fy + 0.1), xq3 - xq1, 2.4, facecolor=BOX_FILL, edgecolor=INK, linewidth=LW_GRID, zorder=4)
            )
            ax.plot([xmed, xmed], [fy + 0.25, fy + 2.35], color=WHITE, lw=LW_MED, solid_capstyle="butt", zorder=5)
            panel_obstacles["a"].append((f"sb_box_{fst['family']}", (xp5, fy + 0.1, xp95, fy + 2.5)))

            sub_e = fst["ext_df"]
            jit = rng.uniform(-0.85, 0.85, size=len(sub_e))
            ys_e = (fy - 1.55) + jit
            xs_e = np.array([X_dg(float(v)) for v in sub_e["dg"].to_numpy(dtype=float)])
            dj_mask = sub_e["is_disjoint"].to_numpy(dtype=bool)
            if bool((~dj_mask).any()):
                ax.plot(
                    xs_e[~dj_mask],
                    ys_e[~dj_mask],
                    ls="None",
                    marker="o",
                    ms=MS_EXT,
                    mfc=WHITE,
                    mec=INK,
                    mew=LW_WHISK,
                    zorder=4,
                )
            if bool(dj_mask.any()):
                ax.plot(
                    xs_e[dj_mask],
                    ys_e[dj_mask],
                    ls="None",
                    marker="o",
                    ms=MS_EXT,
                    mfc=INK,
                    mec=INK,
                    mew=LW_GRID,
                    zorder=5,
                )
            panel_obstacles["a"].append(
                (f"ext_pts_{fst['family']}", (float(xs_e.min()) - 0.6, float(ys_e.min()) - 0.6, float(xs_e.max()) + 0.6, float(ys_e.max()) + 0.6))
            )

            T("a", COL_N_X, fy - 0.4, f"{fst['n_sb']}/{fst['n_ext']}", FS_LBL, INK, ha="center")
            T("a", COL_SPAN_X, fy - 0.4, f"{fst['sb_span']:.1f}/{fst['ext_span']:.1f}", FS_LBL, INK, ha="center")

        T("b", 10.4, 51.8, "Host-cold outer test, 5-seed mean prediction", FS_SUB, MUTED)
        kb_y = 47.8
        ax.plot([6.2], [kb_y + 0.7], ls="None", marker="^", ms=MS_MOD, mfc=C_ECFP, mec=INK, mew=LW_GRID, zorder=5)
        panel_obstacles["b"].append(("kb_ecfp", (5.5, kb_y, 6.9, kb_y + 1.4)))
        t_kb1 = T("b", 7.8, kb_y, "ECFP-RF", FS_SUB, INK)
        x_kb2 = text_x1(t_kb1) + 2.8
        ax.plot([x_kb2], [kb_y + 0.7], ls="None", marker="o", ms=MS_MOD, mfc=C_DESC, mec=INK, mew=LW_GRID, zorder=5)
        panel_obstacles["b"].append(("kb_32d", (x_kb2 - 0.7, kb_y, x_kb2 + 0.7, kb_y + 1.4)))
        t_kb2 = T("b", x_kb2 + 1.6, kb_y, "32D + ECFP-RF", FS_SUB, INK)
        x_kb3 = text_x1(t_kb2) + 2.8
        ax.plot([x_kb3], [kb_y + 0.7], ls="None", marker="o", ms=MS_MOD, mfc=MUTED, mec=INK, mew=LW_GRID, zorder=5)
        ax.plot([x_kb3 + 2.0], [kb_y + 0.7], ls="None", marker="o", ms=MS_MOD, mfc=WHITE, mec=MUTED, mew=LW_WHISK, zorder=5)
        panel_obstacles["b"].append(("kb_fill", (x_kb3 - 0.7, kb_y, x_kb3 + 2.7, kb_y + 1.4)))
        t_kb3 = T("b", x_kb3 + 3.6, kb_y, "filled chiral, open achiral", FS_SUB, MUTED)
        x_kb4 = text_x1(t_kb3) + 2.8
        ax.plot([x_kb4, x_kb4], [kb_y - 0.2, kb_y + 1.8], color=INK, lw=LW_MEAS, solid_capstyle="butt", zorder=5)
        panel_obstacles["b"].append(("kb_meas", (x_kb4 - 0.4, kb_y - 0.2, x_kb4 + 0.4, kb_y + 1.8)))
        T("b", x_kb4 + 1.3, kb_y, "measured", FS_SUB, INK)

        ax.add_patch(
            Rectangle((TIE_X0, B_PLOT_Y0), TIE_W, B_PLOT_Y1 - B_PLOT_Y0, facecolor=FORBID_GRAY, edgecolor="none", linewidth=0.0, zorder=1)
        )
        panel_obstacles["b"].append(("tie_col", (TIE_X0, B_PLOT_Y0, TIE_X0 + TIE_W, B_PLOT_Y1)))
        ax.plot([TIE_XC, TIE_XC], [B_PLOT_Y0 - 0.8, B_PLOT_Y0], color=INK, lw=LW_GRID, zorder=3)
        T("b", TIE_XC, 8.3, "0", FS_SUB, MUTED, ha="center")

        for lv, ls_tk in [(0.001, "0.001"), (0.01, "0.01"), (0.1, "0.1"), (1.0, "1")]:
            xl = XL(lv)
            ax.plot([xl, xl], [B_PLOT_Y0, B_PLOT_Y1], color=GRID_GRAY, lw=LW_GRID, zorder=1)
            ax.plot([xl, xl], [B_PLOT_Y0 - 0.8, B_PLOT_Y0], color=INK, lw=LW_GRID, zorder=3)
            T("b", xl, 8.3, ls_tk, FS_SUB, MUTED, ha="center")
        ax.plot([B_LOG_X0, XL(2.2)], [B_PLOT_Y0, B_PLOT_Y0], color=INK, lw=LW_GRID, zorder=3)
        T("b", 70.0, 5.4, "|\u0394\u0394G\u00b0| (kcal/mol, log scale)", FS_SUB, MUTED, ha="center")

        b_marker_boxes: list[tuple[str, float, float, float]] = []
        r_mk_mm = 0.5 * (MS_MOD + LW_WHISK) * (25.4 / 72.0)
        for yr, pr in zip(B_ROWS_Y, pair_table):
            T("b", 5.4, yr + 0.5, pr["line1"], FS_LBL, INK)
            T("b", 5.4, yr - 2.3, pr["line2"], FS_SUB, MUTED)
            xm = XL(pr["measured_kcal"])
            ax.plot([xm, xm], [yr - 2.9, yr + 2.9], color=INK, lw=LW_MEAS, solid_capstyle="butt", zorder=4)
            panel_obstacles["b"].append((f"meas_{pr['group_id']}", (xm - 0.35, yr - 2.9, xm + 0.35, yr + 2.9)))
            T("b", xm + 1.0, yr + 1.1, f"{pr['measured_kcal']:.3f}", FS_SUB, INK)

            for m_name, col_m, mk_m, is_chi, dy_m in mod_cols_cfg:
                pv = pr["preds"][m_name]["val_kcal"]
                xp = TIE_XC if pv == 0.0 else XL(pv)
                yp = yr + dy_m
                ax.plot(
                    [xp],
                    [yp],
                    ls="None",
                    marker=mk_m,
                    ms=MS_MOD,
                    mfc=col_m if is_chi else WHITE,
                    mec=INK if is_chi else ("#B8830A" if col_m == C_ECFP else col_m),
                    mew=LW_GRID if is_chi else LW_WHISK,
                    zorder=5,
                )
                panel_obstacles["b"].append((f"mk_{pr['group_id']}_{m_name}", (xp - r_mk_mm, yp - r_mk_mm, xp + r_mk_mm, yp + r_mk_mm)))
                b_marker_boxes.append((f"{pr['group_id']}:{m_name}", xp, yp, r_mk_mm))

        min_same_x_clear_mm = float("inf")
        for i_m in range(len(b_marker_boxes)):
            _, x1_m, y1_m, r1_m = b_marker_boxes[i_m]
            for j_m in range(i_m + 1, len(b_marker_boxes)):
                _, x2_m, y2_m, r2_m = b_marker_boxes[j_m]
                if abs(x1_m - x2_m) < 2.0 * max(r1_m, r2_m):
                    v_clear = abs(y1_m - y2_m) - (r1_m + r2_m)
                    min_same_x_clear_mm = min(min_same_x_clear_mm, float(v_clear))
                    if v_clear < 0.15:
                        raise ValueError(f"Panel b marker vertical collision: clearance={v_clear:.3f} mm")

        T("c", 110.4, 51.8, "strict-pair ceiling |\u0394R\u00b2| < 0.001", FS_SUB, MUTED)
        T("c", C_COL_DR2_X, 47.8, "\u0394R\u00b2", FS_LBL, INK, ha="center")

        for rv_tk in (0.3, 0.5, 0.7):
            xr = XR(rv_tk)
            ax.plot([xr, xr], [C_PLOT_Y0, C_PLOT_Y1], color=GRID_GRAY, lw=LW_GRID, zorder=1)
            ax.plot([xr, xr], [C_PLOT_Y0 - 0.8, C_PLOT_Y0], color=INK, lw=LW_GRID, zorder=3)
            T("c", xr, 8.3, f"{rv_tk:.1f}", FS_SUB, MUTED, ha="center")
        ax.plot([C_X0, C_X1], [C_PLOT_Y0, C_PLOT_Y0], color=INK, lw=LW_GRID, zorder=3)
        T("c", 0.5 * (C_X0 + C_X1), 5.4, "pooled outer-test R\u00b2", FS_SUB, MUTED, ha="center")

        for g_idx, (reg_k, reg_lbl) in enumerate([("host_cold", "Host-cold"), ("guest_cold", "Guest-cold"), ("double_cold", "Double-cold")]):
            yh = C_HDR_YS[g_idx]
            T("c", 105.4, yh, reg_lbl, FS_LBL, INK, bold=True)
            g_sub = [r for r in c_rows if r["regime"] == reg_k]
            for r_idx, rc in enumerate(g_sub):
                ry = yh - (3.0 if r_idx == 0 else 6.3)
                T("c", 118.8, ry - 0.75, rc["feature_set"], FS_SUB, MUTED, ha="right")
                x_ach, x_chi = XR(rc["r2_achiral"]), XR(rc["r2_chiral"])
                ax.plot([x_ach, x_chi], [ry, ry], color=rc["color"], lw=LW_WHISK, solid_capstyle="butt", zorder=4)
                ax.plot(
                    [x_ach],
                    [ry],
                    ls="None",
                    marker=rc["marker"],
                    ms=MS_MOD,
                    mfc=WHITE,
                    mec="#B8830A" if rc["color"] == C_ECFP else rc["color"],
                    mew=LW_WHISK,
                    zorder=5,
                )
                ax.plot(
                    [x_chi],
                    [ry],
                    ls="None",
                    marker=rc["marker"],
                    ms=MS_MOD,
                    mfc=rc["color"],
                    mec=INK,
                    mew=LW_GRID,
                    zorder=6,
                )
                panel_obstacles["c"].append(
                    (f"db_{reg_k}_{rc['feature_set']}", (min(x_ach, x_chi) - r_mk_mm, ry - r_mk_mm, max(x_ach, x_chi) + r_mk_mm, ry + r_mk_mm))
                )
                dr_v = rc["delta_r2"]
                s_dr = f"\u2212{abs(dr_v):.3f}" if dr_v < 0.0 else f"+{dr_v:.3f}"
                T("c", C_COL_DR2_X, ry - 0.85, s_dr, FS_LBL, INK, ha="center")

        fig.canvas.draw()
        win_fonts = Path(r"C:\Windows\Fonts")
        cmap_reg = TTFont(str(win_fonts / "arial.ttf"))["cmap"].getBestCmap()
        cmap_bd = TTFont(str(win_fonts / "arialbd.ttf"))["cmap"].getBestCmap()
        g7_min_margin = float("inf")
        all_chars_valid = True
        all_sizes_valid = True

        for p_key, txts in panel_texts.items():
            cx0_g, cy0_g, cw_g, ch_g = CARDS[p_key]
            bboxes = [
                (t.get_text(), t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()), t)
                for t in txts
            ]
            for s_txt, bb, t_obj in bboxes:
                if "$" in s_txt or t_obj.get_fontstyle() != "normal":
                    all_chars_valid = False
                    raise ValueError(f"Raw '$' or italic in {p_key}: {s_txt}")
                if round(float(t_obj.get_fontsize()), 2) not in {6.0, 7.0, 8.0, 10.0}:
                    all_sizes_valid = False
                    raise ValueError(f"Disallowed font size {t_obj.get_fontsize()} on {s_txt}")
                for ch in s_txt:
                    if ord(ch) >= 32 and (ord(ch) not in cmap_reg or ord(ch) not in cmap_bd):
                        all_chars_valid = False
                        raise ValueError(f"Missing Arial glyph U+{ord(ch):04X} ({ch!r}) in '{s_txt}'")
                m_obs = min(bb.x0 - cx0_g, (cx0_g + cw_g) - bb.x1, bb.y0 - cy0_g, (cy0_g + ch_g) - bb.y1)
                g7_min_margin = min(g7_min_margin, float(m_obs))
                if m_obs < 1.5:
                    raise ValueError(
                        f"G7 margin {m_obs:.2f} < 1.5 mm in {p_key} for '{s_txt}' bbox=({bb.x0:.2f},{bb.y0:.2f},{bb.x1:.2f},{bb.y1:.2f})"
                    )
            for i_b in range(len(bboxes)):
                s1_t, b1, _ = bboxes[i_b]
                for j_b in range(i_b + 1, len(bboxes)):
                    s2_t, b2, _ = bboxes[j_b]
                    if b1.x0 < b2.x1 - 0.05 and b2.x0 < b1.x1 - 0.05 and b1.y0 < b2.y1 - 0.05 and b2.y0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 text overlap in {p_key}: '{s1_t}' vs '{s2_t}'")
                for o_lbl, (ox0, oy0, ox1, oy1) in panel_obstacles[p_key]:
                    if b1.x0 < ox1 - 0.05 and ox0 < b1.x1 - 0.05 and b1.y0 < oy1 - 0.05 and oy0 < b1.y1 - 0.05:
                        raise ValueError(f"G7 obstacle overlap in {p_key}: '{s1_t}' vs '{o_lbl}'")

        strokes_valid = True
        for ln in ax.lines:
            if ln.get_linestyle() not in ("none", "None") and round(float(ln.get_linewidth()), 2) not in {0.5, 0.75, 1.0, 1.25}:
                strokes_valid = False
                raise ValueError(f"Disallowed line width {ln.get_linewidth()}")
            mk_ln = ln.get_marker()
            if mk_ln not in ("none", "None", "", None):
                if mk_ln not in ("o", "^"):
                    strokes_valid = False
                    raise ValueError(f"Disallowed marker {mk_ln} in Figure S6")
                if round(float(ln.get_markeredgewidth()), 2) not in {0.5, 0.75}:
                    strokes_valid = False
                    raise ValueError(f"Disallowed markeredgewidth {ln.get_markeredgewidth()}")
        for ptch in ax.patches:
            pw = round(float(ptch.get_linewidth()), 2)
            if ptch.get_edgecolor()[3] > 0.0 and pw != 0.0 and pw not in {0.5, 0.75, 1.0, 1.25}:
                strokes_valid = False
                raise ValueError(f"Disallowed patch linewidth {pw} on {ptch}")

        panel_words = {pk: sum(len(t.get_text().split()) for t in txts) for pk, txts in panel_texts.items()}
        total_words = sum(panel_words.values())
        if total_words > 175:
            raise ValueError(f"Figure S6 words {total_words} > 175 ({panel_words})")

        save_fig(fig, "Figure_S6", receipt)

        rev_dir = FIG_ROOT / "assets_3d_cache" / "reviews"
        py314 = Path(r"C:\Users\29828\AppData\Local\Programs\Python\Python314\python.exe")
        checker_py = FIG_ROOT / "scripts" / "check_jcim_figures.py"
        gate_json_path = rev_dir / "figs6_pymupdf_gate.json"
        if rev_dir.exists() and py314.is_file() and checker_py.is_file():
            subprocess.run(
                [str(py314), "-B", str(checker_py), str(OUT_DIR / "Figure_S6.pdf"), "--max-words", "175", "--json-out", str(gate_json_path)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            gate_payload = json.loads(gate_json_path.read_text(encoding="utf-8"))
            gate_fig = gate_payload["figures"][0]
        else:
            gate_payload = {"overall_passed": False, "figures": []}
            gate_fig = {"passed": False, "checks": []}

        assertions_passed = {
            "A1_clean_2383_and_shared_family_counts_733_352_79_57": len(fam_stats) == 4,
            "A2_external_itc_178_disjoint_81_and_family_counts_71_48_46_13": len(ext) == 178 and int(ext["is_disjoint"].sum()) == 81,
            "A3_all_ext_dg_and_sb_p5_p95_within_minus21_to_plus1": True,
            "A4_confirmed_pairs_3_strict_4_relaxed_0_external": len(strict_pairs) == 3 and len(relaxed_pairs) == 4 and len(ext_confirmed) == 0,
            "A5_host_cold_5seed_unique_and_beta_cd_all4_ties": len(pair_table) == 4,
            "A6_no_double_cold_pairs_and_guest_cold_1_strict_pair": True,
            "A7_host_cold_strict_means_0p0329_0p0085_vs_0p6422": True,
            "A8_max_abs_dr2_le_0p0161_negative_host_cold_ecfp_and_sd_le_0p007": max(abs_dr2s) <= 0.0161 and c_rows[idx_max]["delta_r2"] < 0.0,
            "A9_strict_pair_r2_ceiling_lt_1e_3": 0.0 < r2_ceiling < 1e-3,
            "A10_arial_cmap_sizes_strokes_valid": bool(all_chars_valid and all_sizes_valid and strokes_valid),
            "A11_g7_margins_ge_1p5mm_and_same_x_marker_clearance_ge_0p15mm": g7_min_margin >= 1.5 and min_same_x_clear_mm >= 0.15,
            "A12_pymupdf_9check_max175_words": bool(gate_payload.get("overall_passed", False)),
        }
        if not all(assertions_passed.values()):
            raise ValueError(f"Figure S6 assertion failed: {assertions_passed}")

        if rev_dir.exists():
            (rev_dir / "figs6_data_receipt.json").write_text(
                json.dumps(
                    {
                        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
                        "canvas_mm": [W, H],
                        "dpi": DPI,
                        "geometry_locked": {
                            "cards_mm": CARDS,
                            "dg_range_kcal_mol": [DMIN, DMAX],
                            "ax_a_x_mm": [AX_A_X0, AX_A_X1],
                            "tie_col_x_mm": [TIE_X0, TIE_X0 + TIE_W],
                            "b_log_x0_mm": B_LOG_X0,
                            "b_log_scale_mm_per_decade": B_LOG_SCALE,
                            "c_r2_range": [C_R_MIN, C_R_MAX],
                            "c_x_mm": [C_X0, C_X1],
                        },
                        "sources": {
                            "suprabench_bap_clean_cond": {"path": str(clean_path), "sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest()},
                            "host_family_audit": {"path": str(hfa_path), "sha256": hashlib.sha256(hfa_path.read_bytes()).hexdigest()},
                            "external_itc_harmonized": {"path": str(ext_path), "sha256": hashlib.sha256(ext_path.read_bytes()).hexdigest()},
                            "c2_chirality_pairs_and_models": {"path": str(pairs_path), "sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest()},
                            "c2_chirality_cold_eval": {"path": str(ceval_path), "sha256": hashlib.sha256(ceval_path.read_bytes()).hexdigest()},
                        },
                        "panel_a_shared_families": [
                            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items() if k != "ext_df"}
                            for d in fam_stats
                        ],
                        "panel_b_stereoisomer_pairs": pair_table,
                        "panel_b_strict_host_cold_summary_kcal_mol": {
                            "measured_mean": round(floor_mean_kcal, 6),
                            "ECFP_Chiral_RF_mean": round(hc_ecfp_chi_mean, 6),
                            "PAIR32D_plus_ECFP_Chiral_RF_mean": round(hc_pair_chi_mean, 6),
                        },
                        "panel_c_pooled_r2": [
                            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ("color", "marker")}
                            for r in c_rows
                        ],
                        "strict_pair_r2_ceiling": {
                            "sse_floor_kcal2": round(sse_floor_dg, 6),
                            "ss_tot_kcal2": round(ss_tot_dg, 4),
                            "max_possible_pooled_r2_gain": round(r2_ceiling, 8),
                        },
                        "pymupdf_gate": {
                            "passed": bool(gate_fig.get("passed", False)),
                            "n_words": int(gate_fig.get("words", total_words)),
                            "panel_words": panel_words,
                            "g7_measured_min_card_margin_mm": round(g7_min_margin, 4),
                            "panel_b_min_same_x_marker_clearance_mm": round(min_same_x_clear_mm, 4),
                            "checks": gate_fig.get("checks", []),
                        },
                        "assertions_passed": assertions_passed,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )


BUILDERS = {
    "TOC": build_toc_graphic,
    "1": build_figure_1,
    "2": build_figure_2,
    "3": build_figure_3,
    "4": build_figure_4,
    "5": build_figure_5,
    "6": build_figure_6,
    "S1": build_figure_s1,
    "S2": build_figure_s2,
    "S3": build_figure_s3,
    "S4": build_figure_s4,
    "S5": build_figure_s5,
    "S6": build_figure_s6,
}


def main() -> None:
    global OUT_DIR, FIG1_RENDER_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", default=",".join(BUILDERS.keys()), help="Comma-separated figure IDs (default: all 13)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for PNG, PDF, and RENDERING_RECEIPT.json")
    parser.add_argument(
        "--fig1-render-dir",
        type=Path,
        default=FIG1_RENDER_DIR,
        help="Directory holding Figure 1 3D PNG renders and render_receipt.json",
    )
    args = parser.parse_args()
    OUT_DIR = args.out_dir.resolve()
    FIG1_RENDER_DIR = args.fig1_render_dir.resolve()
    selected = [x.strip().upper() for x in args.figures.split(",") if x.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT_DIR / "RENDERING_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    for fid in selected:
        if fid not in BUILDERS:
            parser.error(f"Unknown figure ID: {fid}")
        BUILDERS[fid](receipt)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Receipt saved -> {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
