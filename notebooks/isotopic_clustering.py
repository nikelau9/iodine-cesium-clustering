"""
Isotopic clustering of seawater samples by 129I and 137Cs.

Author      : Unai Abascal Ruiz
Affiliation : University of Seville / Nuclear Physics Group

Features: selectable variables (True/False) + min-max scaling + automatic or fixed weights
+ automatic outliers (LOF) + algorithm stability (seeds, bootstrap)
+ Monte Carlo propagation of measurement errors.

HOW TO USE
    Everything is chosen in BLOCK 1, table VARIABLES. Each variable has:
      use    -> True / False  (enters the clustering or not)
      log    -> True / False  (log10 before scaling)
      weight -> number        (only with WEIGHTS_MODE = "manual"; influence ∝ weight²)

AVAILABLE VARIABLES
    137Cs, 129I, ratio 129I/137Cs, Temperature, Salinity, Depth,
    Latitude, Longitude.
    - Do not use 137Cs + 129I + ratio together: log(ratio) = log(I) − log(Cs),
      so the third one is redundant (the script warns about it).
    - Temperature does not accept log (it can be negative).
    - Longitude: the study area crosses the 180° meridian, so it is NOT used
      in ±180 degrees (170°E and 170°W would be 340° apart).
      Options in LONGITUDE_MODE: "0_360" (continuous over the Pacific) or
      "sin_cos" (two columns, no cut at all).

SCALING: MinMaxScaler (0-1), then the weight of each variable.

WEIGHTS (Block 1, WEIGHTS_MODE):
    "auto"   -> the weight of each variable is learned from the data with
                weighted k-means (Huang et al., 2005): variables that are
                tight inside the clusters get more weight, noisy ones less,
                constant ones 0. No external grouping is used.
    "manual" -> the "weight" column of VARIABLES is used.

UNCERTAINTY (two sources, kept separate):
    - Block 5, algorithm: k chosen by each seed, ARI between seeds with k fixed,
      bootstrap (80 % subsamples).
    - Block 6, measurement: Monte Carlo perturbing 137Cs, 129I (and T/S if
      there are error columns). Depth, latitude and longitude are not
      perturbed. Includes a zero-perturbation control (must give ARI = 1).

CHOICE OF k: by default with the BIC of a Gaussian mixture model
    (k_criterion = "bic"), within k_range. Also "silhouette" or "stability".
    Set k_fixed to choose k by hand.

AUTOMATIC OUTLIERS (Block 1, OUTLIERS): a Local Outlier Factor (LOF) on the
    isotopes flags anomalous samples; the cut is chosen automatically at the
    largest jump of the score. Each outlier becomes its own cluster.

PHYSICAL RULES (Block 1, RULES): cases of 1-2 samples with a clear end-member
    signature (e.g. FDNPP 2011: high Cs and low ratio) are assigned by
    threshold BEFORE the clustering and do not take part in it. Each rule is
    switched on with True/False. In the Monte Carlo the rules are re-evaluated
    with the perturbed values, so their robustness is measured too.

VALIDATION: if the Excel file has the column COL_MANUAL_GROUP (groups of
    Figure 4), the ARI and the table manual group × cluster are computed.
    This is an independent check: Figure 4 is NOT used to choose weights or k.

Each row is a SAMPLE (station + depth), not a station.

DATA: the Excel file goes in data/own/ (ignored by Git, not uploaded).
    With INCLUDE_MARIS = True the MARIS pairs (data/processed/pairs.csv) are
    added, converted from Bq/m3 to atoms/kg. Column "Source" says "own" or "MARIS".
RESULTS: written to data/results/isotopic_clustering/ (also ignored by Git).

DEPENDENCIES: scikit-learn, pandas, numpy, matplotlib, seaborn, openpyxl.
    Optional: cartopy (maps with coastlines).
"""

# %% CELL 0: Imports
import os
import re
import zipfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

from iodinecesiumclustering.conversion import OWN_COLUMNS, maris_to_own_format
from iodinecesiumclustering.weighting import column_multipliers, learn_weights

print("=" * 70)
print("  ISOTOPIC CLUSTERING — weights learned from the data or fixed by hand")
print("=" * 70)


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 1 — SETTINGS  ████
# ═════════════════════════════════════════════════════════════════════════════

# ── Paths ────────────────────────────────────────────────────────────────────
# The script lives in notebooks/, so the project root is one level up.
# When running cell by cell in Spyder __file__ may not exist: then the current
# working directory is taken as the project root.
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()

EXCEL_NAME = "Datosdefinitivos_ML1_15_11_2026.xlsx"
EXCEL_PATH = ROOT / "data" / "own" / EXCEL_NAME
OUTPUT_DIR = ROOT / "data" / "results" / "isotopic_clustering"
print(f"[Paths] Excel  : {EXCEL_PATH}")
print(f"[Paths] Output : {OUTPUT_DIR}")

COL_SAMPLE = "Sample number"
COL_CS137 = "137Cs concentration"
COL_I129 = "129I concentration"
COL_RATIO = "129I/137Cs at/at"  # RECOMPUTED as I129/Cs137; the Excel column is only a check
COL_LAT = "Latitude"
COL_LON = "Longitude"
COL_REGION = "Region"
COL_TEMPERATURE = "Temperature_C_CTD"
COL_SALINITY = "Salinity_PSU_CTD"
COL_DEPTH = "Depth"
COL_TS_SOURCE = "Fuente_T_S"  # informative
COL_TS_NOTE = "Nota_calidad_T_S"  # informative
COL_MANUAL_GROUP = (
    "Grupo_manual"  # manual grouping (only to validate, never to fit)
)
COL_SOURCE = "Source"  # "own" or "MARIS" (added by the script)
COL_DATE = "Sampling date"  # only filled for MARIS rows

# ── MARIS data ───────────────────────────────────────────────────────────────
# INCLUDE_MARIS = True adds the MARIS pairs (data/processed/pairs.csv, made by
# make_pairs.py) to the own data, converted from Bq/m3 to atoms/kg.
#   MARIS_DECAY_DATE: None keeps MARIS Cs-137 at the sampling date. Use it if
#   the own Cs-137 values are also at the sampling date. If the own values are
#   decay-corrected to a date, write that date here, e.g. "2026-12-15".
#   MARIS rows without a value in an active variable (e.g. Temperature) are
#   removed, because imputing them with the median of other regions has no
#   physical meaning.
INCLUDE_MARIS = False
MARIS_PAIRS_PATH = ROOT / "data" / "processed" / "pairs.csv"
MARIS_DECAY_DATE = None

# Unit of the concentrations (only for figure labels).
CONC_UNIT = "at kg⁻¹"  # check that it matches the Excel file

# ── Error columns (Sigma) ────────────────────────────────────────────────────
# If the Excel file has several columns called "Sigma", pandas renames them
# by ORDER as Sigma, Sigma.1, Sigma.2, Sigma.3. Check that the order matches
# the lines below (Block 2 verifies it with the relative error).
COL_SIGMA_I129 = "Sigma"  # absolute error of 129I concentration
COL_SIGMA_CS137 = "Sigma.2"  # absolute error of 137Cs concentration
COL_SIGMA_RATIO = (
    "Sigma.3"  # absolute error of the ratio (only error bars of Fig. 2)
)
COL_SIGMA_TEMP = "Sigma_Temperature_C_CTD"
COL_SIGMA_SAL = "Sigma_Salinity_PSU_CTD"

# Accepted range of relative error for a Sigma column to be considered the
# error of its variable (median of sigma/value).
RELATIVE_ERROR_RANGE_OK = (0.01, 0.50)

# ══════════════════════════════════════════════════════════════════════════
#   VARIABLE SELECTION  <- EVERYTHING IS CHOSEN HERE
#   use    : True/False -> enters the clustering or not
#   log    : True/False -> log10 before scaling
#   weight : number     -> applied after min-max; influence in k-means ∝ weight²
# ══════════════════════════════════════════════════════════════════════════
VARIABLES = {
    #  name           use      log     weight
    "Cs137": {"use": True, "log": True, "weight": 1.0},
    "I129": {"use": False, "log": True, "weight": 1.0},
    "ratio": {"use": True, "log": True, "weight": 1.0},  # 129I/137Cs
    "Temperature": {
        "use": False,
        "log": False,
        "weight": 0.3,
    },  # no log (T < 0)
    "Salinity": {"use": False, "log": False, "weight": 0.3},
    "Depth": {"use": True, "log": True, "weight": 0.3},
    "Latitude": {"use": False, "log": False, "weight": 1.0},
    "Longitude": {
        "use": False,
        "log": False,
        "weight": 1.0,
    },  # see LONGITUDE_MODE
}

# Longitude: the study area crosses the 180° meridian.
#   "0_360"   -> converts -180..180 to 0..360 (Pacific and Bering stay continuous)
#   "sin_cos" -> two columns sin(lon) and cos(lon); the weight is shared between
#                them so that longitude counts as ONE variable
LONGITUDE_MODE = "0_360"

# ── Variable weights ─────────────────────────────────────────────────────────
#   "auto"   -> learned from the data with weighted k-means (Huang et al., 2005).
#               The "weight" column of VARIABLES is ignored. The weights depend
#               on k and the best k depends on the weights, so both are refined
#               in turn until k does not change.
#   "manual" -> the "weight" column of VARIABLES is used.
#   beta: exponent of weighted k-means (> 1). Larger beta -> more similar weights.
#         With beta = 2 one variable can take almost all the weight; 3 is safer.
#   max_share: warn if one variable takes more than this share of the influence.
WEIGHTS_MODE = "auto"
AUTO_WEIGHTS = {"beta": 3.0, "max_rounds": 5, "max_share": 0.5}

# ══════════════════════════════════════════════════════════════════════════
#   PHYSICAL RULES  <- special cases assigned by threshold (use True/False)
#   The condition is an expression with the variables:
#     Cs137, I129, ratio (in at kg⁻¹ and at/at, WITHOUT log), Temperature,
#     Salinity, Depth (m), Latitude, Longitude.  Operators: & (and), | (or), ~ (not).
#   If a sample meets several rules, the FIRST one in the list wins.
# ══════════════════════════════════════════════════════════════════════════
RULES = [
    # 22@8 and 34@45: their Cs is < 1 sigma above the Pacific, so no automatic
    # method can tell them apart. Switched off by default (use: False).
    {"use": False, "name": "R1", "condition": "(Cs137 > 3e6) & (ratio < 10)"},
]

# ══════════════════════════════════════════════════════════════════════════
#   AUTOMATIC OUTLIERS (LOF)  <- no hand-made thresholds
#   The Local Outlier Factor is computed with standardised log10(Cs137) and
#   log10(ratio). The scores are sorted and cut at the LARGEST JUMP among the
#   "n_candidates" highest; only those above "lof_min" count (1.5 is the
#   usual value in the literature).
# ══════════════════════════════════════════════════════════════════════════
OUTLIERS = {
    "active": True,
    "n_neighbors": 10,
    "n_candidates": 10,
    "lof_min": 1.5,
}

MIN_DEPTH_M = 1.0  # clip before log10 (avoids log10(0))
EXPECTED_DEPTH_RANGE = (8, 4000)  # only to warn about odd values

# ── Clustering parameters ────────────────────────────────────────────────────
CLUSTER_CONFIG = {
    "method": "kmeans",
    "k_scan": True,  # compare several k (elbow, silhouette, BIC, stability)
    "k_range": range(7, 20),  # values of k that are tried (k = 3 to 14)
    "k_criterion": "bic",  # "bic", "stability" or "silhouette"
    #   bic        -> k with the lowest BIC (Gaussian mixture).
    #   stability  -> k with the highest mean ARI between seeds
    #                 and in bootstrap.
    #   silhouette -> k with the highest silhouette.
    "k_fixed": None,  # None = automatic (k_criterion within k_range).
    #   Write a number (e.g. 11) to fix k by hand.
    #   With "k_scan": False it runs faster (no k comparison).
    "kmeans_n_init": 20,
    "seed": 149,  # seed of the "official" result (figures/Excel).
    # Check with the table of Block 5 that it is stable.
}

# ── Algorithm stability ──────────────────────────────────────────────────────
STABILITY_CONFIG = {
    "seeds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "min_cluster_size": 7,
    "n_bootstrap": 200,  # bootstrap repetitions
    "bootstrap_fraction": 0.80,  # fraction of samples in each subsample (without replacement)
    "bootstrap_seed": 321,
}

# ── Monte Carlo of measurement errors ────────────────────────────────────────
MONTECARLO_CONFIG = {
    "active": True,
    "n_iter": 300,
    "seed": 123,
    # The MC uses the same seed and kmeans_n_init as CLUSTER_CONFIG: without
    # perturbation it reproduces the official clustering, so only the
    # measurement error is measured.
}

PLOT_CONFIG = {
    "dpi": 150,
    "save_png": True,
    "save_pdf": True,
    "show": True,
    "marker_size": 80,
    "alpha": 0.70,
    "palette": "auto",  # "auto": tab10 if it fits, tab20 if there are more than 10 groups
}

# Excel column behind each variable
COLUMN_OF = {
    "Cs137": COL_CS137,
    "I129": COL_I129,
    "ratio": COL_RATIO,
    "Temperature": COL_TEMPERATURE,
    "Salinity": COL_SALINITY,
    "Depth": COL_DEPTH,
    "Latitude": COL_LAT,
    "Longitude": COL_LON,
}
LABEL_OF = {
    "Cs137": "¹³⁷Cs",
    "I129": "¹²⁹I",
    "ratio": "¹²⁹I/¹³⁷Cs",
    "Temperature": "Temperature",
    "Salinity": "Salinity",
    "Depth": "Depth",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}

ACTIVE_VARS = [v for v, c in VARIABLES.items() if c["use"]]
if not ACTIVE_VARS:
    raise ValueError("[ERROR] No variable has use=True in VARIABLES.")
if WEIGHTS_MODE not in ("auto", "manual"):
    raise ValueError("[ERROR] WEIGHTS_MODE must be 'auto' or 'manual'.")
for v in ACTIVE_VARS:
    if WEIGHTS_MODE == "manual" and VARIABLES[v]["weight"] <= 0:
        raise ValueError(f"[ERROR] '{v}' has use=True but weight <= 0.")
if VARIABLES["Temperature"]["use"] and VARIABLES["Temperature"]["log"]:
    raise ValueError(
        "[ERROR] Temperature does not accept log (there are negative values). Set log=False."
    )
if VARIABLES["Longitude"]["use"] and VARIABLES["Longitude"]["log"]:
    raise ValueError("[ERROR] Longitude does not accept log. Set log=False.")
if VARIABLES["Latitude"]["use"] and VARIABLES["Latitude"]["log"]:
    raise ValueError("[ERROR] Latitude does not accept log. Set log=False.")
if LONGITUDE_MODE not in ("0_360", "sin_cos"):
    raise ValueError("[ERROR] LONGITUDE_MODE must be '0_360' or 'sin_cos'.")
if all(VARIABLES[v]["use"] for v in ("Cs137", "I129", "ratio")):
    print(
        "⚠ WARNING: Cs137, I129 and ratio active together. With log, log(ratio) = "
        "log(I129) − log(Cs137): the third variable is redundant and doubles the isotopic weight."
    )

# For Fig. 2 (isotope space): X axis = ratio if active, otherwise 129I.
X_FIG2 = (
    "I129"
    if (VARIABLES["I129"]["use"] and not VARIABLES["ratio"]["use"])
    else "ratio"
)
SUFFIX = "_".join(ACTIVE_VARS)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("✓ Settings loaded")
print("  -> Active variables:")
for v in ACTIVE_VARS:
    c = VARIABLES[v]
    extra = f" ({LONGITUDE_MODE})" if v == "Longitude" else ""
    weight_text = "auto" if WEIGHTS_MODE == "auto" else c["weight"]
    print(f"      {v:12s} log={str(c['log']):5s} weight={weight_text}{extra}")
print(
    f"  -> Monte Carlo: {'active' if MONTECARLO_CONFIG['active'] else 'off'} "
    f"({MONTECARLO_CONFIG['n_iter']} iterations)"
)

# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 2 — DATA LOADING AND CHECKS  ████
# ═════════════════════════════════════════════════════════════════════════════


def _repair_strict_xlsx(path):
    """Convert a 'Strict Open XML' workbook into a normal one that openpyxl can read."""
    NS_MAP = {
        "http://purl.oclc.org/ooxml/spreadsheetml/main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "http://purl.oclc.org/ooxml/officeDocument/relationships": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "http://purl.oclc.org/ooxml/package/relationships": "http://schemas.openxmlformats.org/package/2006/relationships",
        "http://purl.oclc.org/ooxml/package/content-types": "http://schemas.openxmlformats.org/package/2006/content-types",
        "http://purl.oclc.org/ooxml/drawingml/main": "http://schemas.openxmlformats.org/drawingml/2006/main",
    }
    try:
        with zipfile.ZipFile(path, "r") as z:
            if "xl/workbook.xml" not in z.namelist():
                return path
            wb_xml = z.read("xl/workbook.xml").decode("utf-8", errors="ignore")
    except (zipfile.BadZipFile, FileNotFoundError, KeyError):
        return path
    if "purl.oclc.org/ooxml" not in wb_xml:
        return path
    print("[Data] 'Strict Open XML Spreadsheet' format detected. Repairing...")
    repaired_path = os.path.splitext(path)[0] + "_repaired.xlsx"
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(
        repaired_path, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename.endswith(".xml") or item.filename.endswith(
                ".rels"
            ):
                text = content.decode("utf-8", errors="ignore")
                for ns_strict, ns_transitional in NS_MAP.items():
                    text = text.replace(ns_strict, ns_transitional)
                text = re.sub(r'\s*conformance="strict"', "", text)
                content = text.encode("utf-8")
            zout.writestr(item, content)
    print(f"[Data] ✓ Repaired copy created at: {repaired_path}")
    return repaired_path


def _impute_by_region(df, col, human_name):
    """Fill gaps with the median of the sample's REGION; if the whole region
    has no value, with the global median. Returns the number imputed."""
    n_missing = int(df[col].isna().sum())
    if n_missing == 0:
        return 0
    missing = df.loc[df[col].isna(), COL_SAMPLE].tolist()
    if COL_REGION in df.columns:
        region_median = df.groupby(COL_REGION)[col].transform("median")
        df[col] = df[col].fillna(region_median)
    df[col] = df[col].fillna(df[col].median())
    print(
        f"[Data] WARNING: {n_missing} sample(s) without {human_name} — imputed with the "
        f"median of their region: {missing}"
    )
    return n_missing


def _check_sigma(df, col_value, col_sigma, name):
    """Check that the error column has a reasonable relative error with respect
    to its variable. If not, the Sigma columns are probably in the wrong order
    and the script stops."""
    valid = (df[col_value] > 0) & (df[col_sigma] > 0)
    if valid.sum() == 0:
        print(f"[Check] {col_sigma}: no values > 0, it cannot be checked.")
        return
    rel = float((df.loc[valid, col_sigma] / df.loc[valid, col_value]).median())
    lo, hi = RELATIVE_ERROR_RANGE_OK
    print(
        f"[Check] {col_sigma} / {col_value}: median relative error = {rel:.1%}"
    )
    if not lo < rel < hi:
        raise ValueError(
            f"[ERROR] '{col_sigma}' does not look like the error of {name} "
            f"(median relative error = {rel:.1%}, expected {lo:.0%}-{hi:.0%}).\n"
            f"  -> Check the order of the Sigma columns in the Excel file "
            f"(available columns: {[c for c in df.columns if c.startswith('Sigma')]})."
        )


def load_maris():
    """Read the MARIS pairs and convert them to the columns and units of the own data."""
    if not MARIS_PAIRS_PATH.is_file():
        raise FileNotFoundError(
            f"\n[ERROR] MARIS pairs not found: {MARIS_PAIRS_PATH}\n"
            "  -> Run notebooks/make_pairs.py first, or set INCLUDE_MARIS = False."
        )
    columns = dict(
        OWN_COLUMNS,
        sample=COL_SAMPLE,
        cs137=COL_CS137,
        i129=COL_I129,
        ratio=COL_RATIO,
        sigma_i129=COL_SIGMA_I129,
        sigma_cs137=COL_SIGMA_CS137,
        sigma_ratio=COL_SIGMA_RATIO,
        lat=COL_LAT,
        lon=COL_LON,
        region=COL_REGION,
        temperature=COL_TEMPERATURE,
        salinity=COL_SALINITY,
        depth=COL_DEPTH,
        date=COL_DATE,
        source=COL_SOURCE,
    )
    maris = maris_to_own_format(
        pd.read_csv(MARIS_PAIRS_PATH), MARIS_DECAY_DATE, columns
    )
    date_text = (
        "sampling date" if MARIS_DECAY_DATE is None else MARIS_DECAY_DATE
    )
    print(f"[MARIS] {len(maris)} pairs read (Cs-137 at {date_text})")

    # Remove rows without a value in an active variable (no imputation for MARIS).
    needed = [
        COLUMN_OF[v]
        for v in ("Temperature", "Salinity", "Depth", "Latitude", "Longitude")
        if VARIABLES[v]["use"]
    ]
    missing = maris[needed].isna().any(axis=1)
    if missing.any():
        print(
            f"[MARIS] {int(missing.sum())} pair(s) removed: no value in "
            f"{[c for c in needed if maris[c].isna().any()]}"
        )
    maris = maris[~missing]
    print(
        f"[MARIS] {len(maris)} pairs added. Regions: {maris[COL_REGION].value_counts().to_dict()}"
    )
    return maris


def load_data(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"\n[ERROR] File not found: {path}\n"
            "  -> Put the Excel file in data/own/ or check EXCEL_NAME."
        )
    path_to_read = _repair_strict_xlsx(path)
    try:
        df = pd.read_excel(path_to_read, engine="openpyxl")
        print("[Data] Read with openpyxl (.xlsx)")
    except Exception as e1:
        try:
            df = pd.read_excel(path, engine="xlrd")
            print("[Data] Read with xlrd (.xls)")
        except Exception as e2:
            try:
                df = pd.read_csv(path)
                print("[Data] Read as CSV (fallback)")
            except Exception as e3:
                raise ValueError(
                    "\n[ERROR] The file could not be read in any format.\n"
                    f"openpyxl: {e1}\nxlrd: {e2}\ncsv: {e3}\n"
                )

    print(f"[Data] Initial shape: {df.shape[0]} rows × {df.shape[1]} cols")
    df[COL_SOURCE] = "own"
    if INCLUDE_MARIS:
        df = pd.concat([df, load_maris()], ignore_index=True)
        print(
            f"[Data] Shape with MARIS: {df.shape[0]} rows × {df.shape[1]} cols"
        )

    for col in [COL_CS137, COL_I129]:
        if col not in df.columns:
            raise ValueError(
                f"[ERROR] Column '{col}' not found.\n"
                f"Available columns: {list(df.columns)}"
            )
    df[COL_CS137] = pd.to_numeric(df[COL_CS137], errors="coerce")
    df[COL_I129] = pd.to_numeric(df[COL_I129], errors="coerce")

    if COL_SAMPLE not in df.columns:
        df.insert(0, COL_SAMPLE, [f"S{i+1:04d}" for i in range(len(df))])

    df = df.dropna(subset=[COL_CS137, COL_I129])
    df = df[(df[COL_CS137] > 0) & (df[COL_I129] > 0)].reset_index(drop=True)

    # Ratio: ALWAYS I129/Cs137 (consistent with the Monte Carlo). The Excel
    # column, if present, is kept separately and only used as a check.
    ratio_calc = df[COL_I129] / df[COL_CS137]
    if COL_RATIO in df.columns:
        ratio_excel = pd.to_numeric(df[COL_RATIO], errors="coerce")
        rel_diff = ((ratio_excel - ratio_calc).abs() / ratio_calc).dropna()
        if len(rel_diff) > 0:
            print(
                f"[Check] Excel ratio vs I129/Cs137: median relative "
                f"difference = {rel_diff.median():.2%}, maximum = {rel_diff.max():.2%}"
            )
            if rel_diff.max() > 0.05:
                worst = df.loc[
                    rel_diff[rel_diff > 0.05].index, COL_SAMPLE
                ].tolist()
                print(
                    f"  ⚠ WARNING: {len(worst)} sample(s) with difference > 5 % "
                    f"(check the Excel file): {worst}"
                )
        df[COL_RATIO + " (Excel)"] = ratio_excel
    df[COL_RATIO] = ratio_calc

    # Physical and geographical variables: required only if active.
    # (Depth, Lat and Lon are also loaded if present, for figures/Excel.)
    for v in ("Temperature", "Salinity", "Depth", "Latitude", "Longitude"):
        col = COLUMN_OF[v]
        if col not in df.columns:
            if VARIABLES[v]["use"]:
                raise ValueError(
                    f"[ERROR] Column '{col}' ({v}) not found, but use=True.\n"
                    f"Available columns: {list(df.columns)}"
                )
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if VARIABLES[v]["use"]:
            _impute_by_region(df, col, v)

    if COL_LON in df.columns:
        out_lon = df[(df[COL_LON] < -180) | (df[COL_LON] > 360)]
        if len(out_lon):
            print(
                f"  ⚠ WARNING: {len(out_lon)} longitude(s) outside -180..360: "
                f"{list(zip(out_lon[COL_SAMPLE], out_lon[COL_LON]))}"
            )

    # Depth: range check (the clip to >= 1 m is done when building X).
    if COL_DEPTH in df.columns:
        lo, hi = EXPECTED_DEPTH_RANGE
        out = df[(df[COL_DEPTH] < lo) | (df[COL_DEPTH] > hi)]
        print(
            f"[Data] Depth: min = {df[COL_DEPTH].min():g} m, max = {df[COL_DEPTH].max():g} m"
        )
        if len(out) > 0:
            print(
                f"  ⚠ WARNING: {len(out)} sample(s) outside {lo}-{hi} m: "
                f"{list(zip(out[COL_SAMPLE], out[COL_DEPTH]))}"
            )
        n_clipped = int((df[COL_DEPTH] < MIN_DEPTH_M).sum())
        if (
            n_clipped > 0
            and VARIABLES["Depth"]["use"]
            and VARIABLES["Depth"]["log"]
        ):
            print(
                f"  ⚠ WARNING: {n_clipped} sample(s) with depth < {MIN_DEPTH_M} m — "
                f"{MIN_DEPTH_M} m will be used for the log10."
            )

    # Isotope error columns (optional, but checked if present).
    global MC_ISOTOPES_AVAILABLE, MC_TS_AVAILABLE
    MC_ISOTOPES_AVAILABLE = True
    for col, name in [
        (COL_SIGMA_I129, "Sigma (I129)"),
        (COL_SIGMA_CS137, "Sigma (Cs137)"),
    ]:
        if col not in df.columns:
            print(
                f"[Data] WARNING: error column '{col}' ({name}) not found — "
                "the Monte Carlo will NOT perturb Cs137/I129."
            )
            MC_ISOTOPES_AVAILABLE = False
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            n_missing_sigma = int(df[col].isna().sum())
            if n_missing_sigma > 0:
                print(
                    f"[Data] WARNING: {n_missing_sigma} sample(s) without {name} — "
                    "error 0 in the Monte Carlo (not perturbed)."
                )
                df[col] = df[col].fillna(0.0)
            df[col] = df[col].abs()
    if MC_ISOTOPES_AVAILABLE:
        _check_sigma(df, COL_I129, COL_SIGMA_I129, "129I")
        _check_sigma(df, COL_CS137, COL_SIGMA_CS137, "137Cs")

    MC_TS_AVAILABLE = True
    for col, name in [
        (COL_SIGMA_TEMP, "Sigma Temperature"),
        (COL_SIGMA_SAL, "Sigma Salinity"),
    ]:
        if col not in df.columns:
            print(
                f"[Data] WARNING: error column '{col}' ({name}) not found — "
                "the Monte Carlo will NOT perturb Temperature/Salinity."
            )
            MC_TS_AVAILABLE = False
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).abs()

    if COL_TS_SOURCE in df.columns:
        print(f"[Data] Distribution of {COL_TS_SOURCE}:")
        for source, n in df[COL_TS_SOURCE].value_counts(dropna=False).items():
            print(f"    {source}: {n}")
    if COL_TS_NOTE in df.columns:
        notes = df.loc[df[COL_TS_NOTE].notna(), [COL_SAMPLE, COL_TS_NOTE]]
        if len(notes) > 0:
            print(
                f"[Data] WARNING: {len(notes)} sample(s) with a T/S quality note:"
            )
            for _, r in notes.iterrows():
                print(f"    Sample {r[COL_SAMPLE]}: {r[COL_TS_NOTE]}")

    print(f"[Data] ✓ {len(df)} valid samples loaded\n")
    return df


def describe_data(df):
    print("─" * 60)
    print("  DESCRIPTIVE STATISTICS")
    print("─" * 60)
    cols = [
        c
        for c in [
            COL_CS137,
            COL_I129,
            COL_RATIO,
            COL_TEMPERATURE,
            COL_SALINITY,
            COL_DEPTH,
            COL_LAT,
            COL_LON,
        ]
        if c in df.columns
    ]
    print(df[cols].describe().to_string())
    print("─" * 60 + "\n")


df = load_data(EXCEL_PATH)
describe_data(df)


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 3 — FEATURES  ████
# ═════════════════════════════════════════════════════════════════════════════


def base_values(df):
    """Dictionary {variable: array} with the UNTRANSFORMED values.
    In the Monte Carlo Cs137/I129/ratio/T/S are replaced by the perturbed ones.
    """
    vals = {}
    for v, col in COLUMN_OF.items():
        if col in df.columns:
            vals[v] = df[col].values.astype(float)
    return vals


def _transform(v, x):
    """Return a list of (column_name, array) for variable v."""
    cfg = VARIABLES[v]
    x = np.asarray(x, dtype=float)
    if v == "Longitude":
        if LONGITUDE_MODE == "0_360":
            return [("Longitude_0_360", np.mod(x, 360.0))]
        rad = np.deg2rad(x)
        return [("Longitude_sin", np.sin(rad)), ("Longitude_cos", np.cos(rad))]
    if cfg["log"]:
        minimum = MIN_DEPTH_M if v == "Depth" else 1e-30
        return [(f"log10_{v}", np.log10(np.clip(x, minimum, None)))]
    return [(v, x)]


def build_X_raw(vals):
    """UNSCALED matrix with the active variables, in the order of VARIABLES.
    Returns (X_raw, column_names, weight_per_column)."""
    cols, names, weights = [], [], []
    for v in ACTIVE_VARS:
        parts = _transform(v, vals[v])
        # If a variable takes several columns (Longitude sin/cos), its weight is
        # shared (÷√n) so that in total it weighs the same as a single variable.
        col_weight = VARIABLES[v]["weight"] / np.sqrt(len(parts))
        for name, arr in parts:
            cols.append(arr)
            names.append(name)
            weights.append(col_weight)
    return (
        np.column_stack(cols).astype(np.float64),
        names,
        np.array(weights, dtype=float),
    )


def preprocess(df):
    X_raw, names, weight_vector = build_X_raw(base_values(df))
    if WEIGHTS_MODE == "auto":
        weight_vector = np.ones_like(
            weight_vector
        )  # learned later, in Block 4
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X_raw) * weight_vector
    influence = weight_vector**2 / (weight_vector**2).sum()
    print(f"[Preprocessing] Columns ({len(names)}): {names}")
    print(
        "[Preprocessing] Relative influence on the distance (∝ weight²): "
        + ", ".join(f"{n}={p:.1%}" for n, p in zip(names, influence))
    )
    print(f"[Preprocessing] Shape X: {X.shape}\n")
    return X, scaler, weight_vector, names


def apply_scaling_and_weights(X_raw, scaler, weight_vector):
    """ALREADY FITTED scaler (not refitted) + weights — for the Monte Carlo."""
    return scaler.transform(X_raw) * weight_vector


ACTIVE_RULES = [r for r in RULES if r["use"]]


def apply_rules(vals):
    """Return an array with the index of the rule each sample meets
    (-1 = none). The first rule that is met wins. LOF outliers come after
    the rules, with indices len(ACTIVE_RULES), len(ACTIVE_RULES) + 1, ..."""
    global LOF_SCORES
    n = len(next(iter(vals.values())))
    out = np.full(n, -1)
    env = {kname: np.asarray(v, dtype=float) for kname, v in vals.items()}
    for j, r in enumerate(ACTIVE_RULES):
        try:
            cond = np.asarray(
                eval(r["condition"], {"__builtins__": {}, "np": np}, env),
                dtype=bool,
            )
        except Exception as e:
            raise ValueError(
                f"[ERROR] Rule '{r['name']}': invalid condition "
                f"('{r['condition']}'): {e}"
            )
        out[(out == -1) & cond] = j
    if OUTLIERS["active"]:
        free = np.where(out == -1)[0]
        Z = StandardScaler().fit_transform(
            np.column_stack(
                [
                    np.log10(np.clip(env["Cs137"][free], 1e-30, None)),
                    np.log10(np.clip(env["ratio"][free], 1e-30, None)),
                ]
            )
        )
        sc = (
            -LocalOutlierFactor(n_neighbors=OUTLIERS["n_neighbors"])
            .fit(Z)
            .negative_outlier_factor_
        )
        order = np.argsort(-sc)[: OUTLIERS["n_candidates"] + 1]
        top = sc[order]
        n_out = (
            int(np.argmax(top[:-1] / top[1:])) + 1
        )  # cut at the largest relative jump
        n_out = int((top[:n_out] > OUTLIERS["lof_min"]).sum())
        for j_out, i_loc in enumerate(order[:n_out]):
            out[free[i_loc]] = len(ACTIVE_RULES) + j_out
        LOF_SCORES = np.full(n, np.nan)
        LOF_SCORES[free] = sc
    return out


X, scaler, WEIGHT_VECTOR, FEATURES = preprocess(df)
N_FEATURES = X.shape[1]

LOF_SCORES = None
RULE = apply_rules(base_values(df))
N_SPECIAL = int(RULE.max() + 1) if (RULE >= 0).any() else 0
MASK_CL = RULE < 0  # samples that go into the clustering
XC = X[MASK_CL]
print(
    f"[Rules] {len(ACTIVE_RULES)} active rule(s); {int((~MASK_CL).sum())} sample(s) "
    f"set aside (rules + LOF outliers), {int(MASK_CL.sum())} go into the clustering."
)


def _sample_list(mask):
    sel = df.loc[mask]
    return [f"{a}@{z:g}m" for a, z in zip(sel[COL_SAMPLE], sel[COL_DEPTH])]


for j, r in enumerate(ACTIVE_RULES):
    print(
        f"    · Rule {j+1} (cluster k+{j})  [{r['condition']}] -> {_sample_list(RULE == j) or '(none)'}"
    )
if OUTLIERS["active"]:
    n_out = N_SPECIAL - len(ACTIVE_RULES)
    print(f"[LOF outliers] {max(n_out, 0)} detected automatically:")
    for j_out in range(max(n_out, 0)):
        jj = len(ACTIVE_RULES) + j_out
        i0 = np.where(RULE == jj)[0][0]
        print(
            f"    · {_sample_list(RULE == jj)}  (LOF = {LOF_SCORES[i0]:.2f}, cluster k+{jj})"
        )
    top6 = np.argsort(-np.nan_to_num(LOF_SCORES, nan=-1))[:6]
    print(
        "    Highest LOF scores: "
        + ", ".join(
            f"{df[COL_SAMPLE].iloc[i]}@{df[COL_DEPTH].iloc[i]:g}m={LOF_SCORES[i]:.2f}"
            for i in top6
        )
    )


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 4 — CLUSTERING  ████
# ═════════════════════════════════════════════════════════════════════════════


def choose_k_by_silhouette(Z, k_range, seed, n_init):
    ks, inertias, silhouettes = [], [], []
    for kk in k_range:
        if kk < 2 or kk >= len(Z):
            continue
        km = KMeans(n_clusters=kk, n_init=n_init, random_state=seed)
        labels_k = km.fit_predict(Z)
        ks.append(kk)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(Z, labels_k))
    k_best = ks[int(np.argmax(silhouettes))]
    return k_best, ks, inertias, silhouettes


def bic_by_k(Z, ks_, seed):
    """BIC of a Gaussian mixture model (full covariance) for each k."""
    out = []
    for kk in ks_:
        gm = GaussianMixture(
            n_components=kk,
            covariance_type="full",
            n_init=10,
            random_state=seed,
            reg_covar=1e-4,
        ).fit(Z)
        out.append(gm.bic(Z))
    return out


def stability_by_k(Z, ks_, n_boot=50, n_seeds=10):
    """For each k: mean ARI between seeds and median bootstrap ARI (80 %).
    The stability score is the mean of both."""
    rng_s = np.random.default_rng(STABILITY_CONFIG["bootstrap_seed"])
    out = []
    for kk in ks_:
        ref_k = KMeans(
            n_clusters=kk,
            n_init=CLUSTER_CONFIG["kmeans_n_init"],
            random_state=CLUSTER_CONFIG["seed"],
        ).fit_predict(Z)
        a_seeds = np.mean(
            [
                adjusted_rand_score(
                    ref_k,
                    KMeans(
                        n_clusters=kk,
                        n_init=CLUSTER_CONFIG["kmeans_n_init"],
                        random_state=sd,
                    ).fit_predict(Z),
                )
                for sd in range(1, n_seeds + 1)
            ]
        )
        a_b = []
        for _ in range(n_boot):
            idx = np.sort(
                rng_s.choice(len(Z), int(round(0.8 * len(Z))), replace=False)
            )
            a_b.append(
                adjusted_rand_score(
                    ref_k[idx],
                    KMeans(
                        n_clusters=kk,
                        n_init=CLUSTER_CONFIG["kmeans_n_init"],
                        random_state=CLUSTER_CONFIG["seed"],
                    ).fit_predict(Z[idx]),
                )
            )
        out.append(
            (
                a_seeds,
                float(np.median(a_b)),
                (a_seeds + float(np.median(a_b))) / 2,
            )
        )
    return out


# ── Automatic weights (weighted k-means) ─────────────────────────────────────
def pick_k(Z):
    """k chosen by k_criterion within k_range, on the matrix Z."""
    ks_ = [kk for kk in CLUSTER_CONFIG["k_range"] if 2 <= kk < len(Z)]
    criterion = CLUSTER_CONFIG["k_criterion"]
    if criterion == "bic":
        return ks_[int(np.argmin(bic_by_k(Z, ks_, CLUSTER_CONFIG["seed"])))]
    if criterion == "silhouette":
        return choose_k_by_silhouette(
            Z, ks_, CLUSTER_CONFIG["seed"], CLUSTER_CONFIG["kmeans_n_init"]
        )[0]
    return ks_[int(np.argmax([e[2] for e in stability_by_k(Z, ks_)]))]


LEARNED_WEIGHTS = None
if WEIGHTS_MODE == "auto":
    beta = AUTO_WEIGHTS["beta"]
    XC_unit = X[MASK_CL]  # min-max scaled, all weights = 1
    print(
        f"[Auto weights] Weighted k-means (Huang et al., 2005), beta = {beta}"
    )
    k_round = CLUSTER_CONFIG["k_fixed"] or pick_k(XC_unit)
    for rnd in range(1, AUTO_WEIGHTS["max_rounds"] + 1):
        LEARNED_WEIGHTS, _ = learn_weights(
            XC_unit,
            k_round,
            beta=beta,
            seed=CLUSTER_CONFIG["seed"],
            n_init=CLUSTER_CONFIG["kmeans_n_init"],
        )
        Z = XC_unit * column_multipliers(LEARNED_WEIGHTS, beta)
        k_next = CLUSTER_CONFIG["k_fixed"] or pick_k(Z)
        print(
            f"  round {rnd}: weights learned with k = {k_round} -> "
            + ", ".join(
                f"{n}={w:.3f}" for n, w in zip(FEATURES, LEARNED_WEIGHTS)
            )
            + f"  (best k with these weights = {k_next})"
        )
        if k_next == k_round:
            break
        k_round = k_next
    else:
        print(
            "  ⚠ WARNING: k still changes after max_rounds; the last weights are used."
        )
    WEIGHT_VECTOR = column_multipliers(LEARNED_WEIGHTS, beta)
    X = X * WEIGHT_VECTOR
    XC = X[MASK_CL]
    influence = WEIGHT_VECTOR**2 / (WEIGHT_VECTOR**2).sum()
    print(
        "[Auto weights] Relative influence on the distance: "
        + ", ".join(f"{n}={p:.1%}" for n, p in zip(FEATURES, influence))
    )
    top = int(np.argmax(influence))
    if influence[top] > AUTO_WEIGHTS["max_share"]:
        print(
            f"  ⚠ WARNING: {FEATURES[top]} takes {influence[top]:.0%} of the influence: "
            "the clustering is almost one-dimensional. Increase beta or use manual weights."
        )
    print("  (the Monte Carlo and the bootstrap keep these weights fixed)\n")

# 2D PCA ONLY for plotting (on the already weighted data).
_pca_vis = PCA(
    n_components=min(2, N_FEATURES), random_state=CLUSTER_CONFIG["seed"]
)
X_vis = _pca_vis.fit_transform(X)
_var_exp = _pca_vis.explained_variance_ratio_
if N_FEATURES == 1:  # with one variable there is no PC2: filled with zeros
    X_vis = np.column_stack([X_vis, np.zeros(len(X_vis))])
    _var_exp = np.append(_var_exp, 0.0)
print(
    f"[2D PCA] Explained variance PC1/PC2: {_var_exp[0]*100:.1f}% / {_var_exp[1]*100:.1f}%"
)
_loadings = pd.DataFrame(
    _pca_vis.components_.T,
    index=FEATURES,
    columns=["PC1", "PC2"][: _pca_vis.n_components_],
)
print(
    "[2D PCA] Loadings (they also reflect the weights, not only the physical variance):"
)
print(_loadings.to_string())


bics, stab = [], []
if CLUSTER_CONFIG["k_scan"]:
    print("[Choice of k] Computing inertia, silhouette and BIC for each k...")
    k_sil, ks, inertias, silhouettes = choose_k_by_silhouette(
        XC,
        CLUSTER_CONFIG["k_range"],
        CLUSTER_CONFIG["seed"],
        CLUSTER_CONFIG["kmeans_n_init"],
    )
    bics = bic_by_k(XC, ks, CLUSTER_CONFIG["seed"])
    k_bic = ks[int(np.argmin(bics))]
    print("  Computing stability (seeds + bootstrap) for each k...")
    stab = stability_by_k(XC, ks)
    k_stab = ks[int(np.argmax([e[2] for e in stab]))]
    for kk, ss, bb, ee in zip(ks, silhouettes, bics, stab):
        n_small = int(
            (
                np.bincount(
                    KMeans(
                        n_clusters=kk,
                        n_init=CLUSTER_CONFIG["kmeans_n_init"],
                        random_state=CLUSTER_CONFIG["seed"],
                    ).fit_predict(XC)
                )
                <= 3
            ).sum()
        )
        print(
            f"    k={kk:2d}  silhouette={ss:.4f}  BIC={bb:9.1f}  ARI_seeds={ee[0]:.3f}  "
            f"ARI_bootstrap={ee[1]:.3f}  stability={ee[2]:.3f}  clusters≤3={n_small}"
        )
    print(
        f"  k by silhouette = {k_sil}   |   k by BIC = {k_bic}   |   k by stability = {k_stab}"
    )
    k_best = {"bic": k_bic, "silhouette": k_sil, "stability": k_stab}[
        CLUSTER_CONFIG["k_criterion"]
    ]
    if CLUSTER_CONFIG["k_fixed"]:
        print(
            f"  (criterion '{CLUSTER_CONFIG['k_criterion']}' would have chosen k = {k_best}, "
            f"but it is NOT used: k_fixed = {CLUSTER_CONFIG['k_fixed']})"
        )
    else:
        print(
            f"  -> criterion '{CLUSTER_CONFIG['k_criterion']}': k = {k_best}"
        )
    if not CLUSTER_CONFIG["k_fixed"] and k_best in (min(ks), max(ks)):
        print(
            "  ⚠ WARNING: the chosen k is at the EDGE of the tested range — widen k_range."
        )
else:
    k_best = CLUSTER_CONFIG["k_fixed"] or 5
    ks, inertias, silhouettes = [], [], []

k = CLUSTER_CONFIG["k_fixed"] or k_best
if CLUSTER_CONFIG["k_fixed"]:
    print(
        f"\n  ★ k FIXED BY HAND: k = {k}  (k_fixed) — it is used in the whole analysis"
    )

clusterer = KMeans(
    n_clusters=k,
    n_init=CLUSTER_CONFIG["kmeans_n_init"],
    random_state=CLUSTER_CONFIG["seed"],
)
labels_cl = clusterer.fit_predict(
    XC
)  # labels ONLY of the samples in the clustering


def combine(labels_clustering, rule):
    """Full labels: 0..k-1 for clusters, k, k+1… for rules and outliers."""
    out = np.empty(len(rule), dtype=int)
    out[rule < 0] = labels_clustering
    out[rule >= 0] = k + rule[rule >= 0]
    return out


labels = combine(labels_cl, RULE)
CLUSTER_NAME = {c: f"Cluster {c:02d}" for c in range(k)}
CLUSTER_NAME.update({k + j: f"Cluster {k + j:02d}" for j in range(N_SPECIAL)})
SHORT_NAME = {c: f"C{c:02d}" for c in range(k)}
SHORT_NAME.update({k + j: f"C{k + j:02d}" for j in range(N_SPECIAL)})

sil = silhouette_score(XC, labels_cl)
db = davies_bouldin_score(XC, labels_cl)
print(
    f"\n[Clustering] KMEANS  k={k}  (on {len(XC)} samples; metrics without rule/outlier samples)"
)
print(f"  Silhouette score     = {sil:.4f}")
print(f"  Davies-Bouldin score = {db:.4f}")

sizes = {int(i): int((labels == i).sum()) for i in np.unique(labels)}
print(f"  Samples per cluster: {sizes}")
small = {
    c: n
    for c, n in sizes.items()
    if c < k and n < STABILITY_CONFIG["min_cluster_size"]
}
if small:
    print(
        f"  ⚠ WARNING: cluster(s) with fewer than {STABILITY_CONFIG['min_cluster_size']} "
        f"samples (treat them as isolated cases): {small}"
    )

cluster_ids = sorted(np.unique(labels).tolist())
df["pca_x"] = X_vis[:, 0]
df["pca_y"] = X_vis[:, 1]
df["cluster_id"] = labels
df["cluster_name"] = df["cluster_id"].map(CLUSTER_NAME)
df["cluster_label"] = df["cluster_id"].map(
    lambda cid: f"{CLUSTER_NAME[cid]} (n={sizes.get(cid, 0)})"
)
print("\n  Samples per cluster:")
print(df["cluster_label"].value_counts().sort_index().to_string())

# ── Validation against the groups of Figure 4 (if the column exists) ────────
MANUAL_TABLE, MANUAL_ARI = None, None
if COL_MANUAL_GROUP in df.columns:
    m_man = df[COL_MANUAL_GROUP].notna() & (
        df[COL_MANUAL_GROUP].astype(str).str.strip() != ""
    )
    if m_man.sum() > 1:
        MANUAL_ARI = adjusted_rand_score(
            df.loc[m_man, COL_MANUAL_GROUP].astype(str), labels[m_man.values]
        )
        MANUAL_TABLE = pd.crosstab(
            df[COL_MANUAL_GROUP].fillna("(unassigned)"),
            df["cluster_id"].map(SHORT_NAME),
        )
        print(
            f"\n[Validation] ARI with '{COL_MANUAL_GROUP}' ({int(m_man.sum())} assigned samples): "
            f"{MANUAL_ARI:.3f}"
        )
        print(MANUAL_TABLE.to_string())


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 5 — ALGORITHM STABILITY  ████
#    5a) k chosen by each seed (is the choice of k stable?)
#    5b) ARI between seeds with k FIXED (initialisation instability)
#    5c) Bootstrap: recluster 80 % subsamples and compare with the official one
# ═════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  BLOCK 5 — ALGORITHM STABILITY")
print("=" * 60)

seed_list = STABILITY_CONFIG["seeds"]

# 5a) k chosen by each seed
k_by_seed, sil_by_seed = {}, {}
if CLUSTER_CONFIG["k_scan"]:
    for s in seed_list:
        k_s, ks_s, _, sil_s = choose_k_by_silhouette(
            XC, CLUSTER_CONFIG["k_range"], s, CLUSTER_CONFIG["kmeans_n_init"]
        )
        if CLUSTER_CONFIG["k_criterion"] in ("bic", "stability"):
            b_s = bic_by_k(XC, ks_s, s)
            k_s = ks_s[int(np.argmin(b_s))]
        k_by_seed[s], sil_by_seed[s] = k_s, max(sil_s)
    k_freq = pd.Series(k_by_seed).value_counts().sort_index()
    print(
        f"  5a) k that the BIC would choose with each seed (informative only"
        + (
            f"; k = {k} fixed by hand is used"
            if CLUSTER_CONFIG["k_fixed"]
            else ""
        )
        + "):",
        dict(k_by_seed),
    )
    print("      Frequency of each k:", k_freq.to_dict())

# 5b) ARI between seeds with k fixed
labels_by_seed = {}
for s in seed_list:
    labels_by_seed[s] = KMeans(
        n_clusters=k, n_init=CLUSTER_CONFIG["kmeans_n_init"], random_state=s
    ).fit_predict(XC)
n_seeds = len(seed_list)
ari_matrix = np.array(
    [
        [
            adjusted_rand_score(labels_by_seed[a], labels_by_seed[b])
            for b in seed_list
        ]
        for a in seed_list
    ]
)
ari_off_diagonal = ari_matrix[np.triu_indices(n_seeds, k=1)]
print(
    f"  5b) ARI between seeds (k={k} fixed): mean={ari_off_diagonal.mean():.3f}  "
    f"min={ari_off_diagonal.min():.3f}"
)

# 5c) Bootstrap (subsamples without replacement)
rng_boot = np.random.default_rng(STABILITY_CONFIG["bootstrap_seed"])
n_total = len(XC)
n_sub = int(round(STABILITY_CONFIG["bootstrap_fraction"] * n_total))
ari_boot = []
for _ in range(STABILITY_CONFIG["n_bootstrap"]):
    idx = np.sort(rng_boot.choice(n_total, n_sub, replace=False))
    labels_b = KMeans(
        n_clusters=k,
        n_init=CLUSTER_CONFIG["kmeans_n_init"],
        random_state=CLUSTER_CONFIG["seed"],
    ).fit_predict(XC[idx])
    ari_boot.append(adjusted_rand_score(labels_cl[idx], labels_b))
ari_boot = np.array(ari_boot)
print(
    f"  5c) Bootstrap ({STABILITY_CONFIG['n_bootstrap']} × {n_sub}/{n_total} samples): "
    f"ARI with the official one: median={np.median(ari_boot):.3f}  "
    f"P5={np.percentile(ari_boot, 5):.3f}  P95={np.percentile(ari_boot, 95):.3f}"
)

fig_ari, (axa, axb) = plt.subplots(1, 2, figsize=(15, 6.5))
im = axa.imshow(ari_matrix, vmin=0, vmax=1, cmap="RdYlGn")
axa.set_xticks(range(n_seeds))
axa.set_xticklabels(seed_list)
axa.set_yticks(range(n_seeds))
axa.set_yticklabels(seed_list)
axa.set_xlabel("Seed")
axa.set_ylabel("Seed")
axa.set_title(
    f"ARI between seeds (k={k} fixed, mean={ari_off_diagonal.mean():.3f})",
    fontweight="bold",
)
for i in range(n_seeds):
    for j in range(n_seeds):
        axa.text(
            j,
            i,
            f"{ari_matrix[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7,
        )
plt.colorbar(im, ax=axa, label="Adjusted Rand Index")
axb.hist(ari_boot, bins=20, color="#2980b9", alpha=0.8, edgecolor="white")
axb.axvline(
    np.median(ari_boot),
    color="#e74c3c",
    ls="--",
    label=f"median = {np.median(ari_boot):.3f}",
)
axb.set_xlabel("ARI (subsample vs official)")
axb.set_ylabel("Frequency")
axb.set_title("Bootstrap (80 % of the samples)", fontweight="bold")
axb.legend()
axb.grid(True, alpha=0.3)
plt.tight_layout()
fig_ari.savefig(
    OUTPUT_DIR / "stability_seeds_bootstrap.png",
    dpi=PLOT_CONFIG["dpi"],
    bbox_inches="tight",
)
print("  [Saved] stability_seeds_bootstrap.png")
if PLOT_CONFIG["show"]:
    plt.show()
plt.close(fig_ari)


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 6 — MONTE CARLO: PROPAGATION OF MEASUREMENT ERRORS  ████
# ═════════════════════════════════════════════════════════════════════════════


def _update_coassociation(mat, lab):
    for cid in np.unique(lab):
        idx = np.where(lab == cid)[0]
        mat[np.ix_(idx, idx)] += 1


def _robustness(co, labels_ref):
    """Mean co-assignment of each sample with the other members of its cluster."""
    n = len(labels_ref)
    out = np.full(n, np.nan)
    for i in range(n):
        mates = np.where((labels_ref == labels_ref[i]) & (np.arange(n) != i))[
            0
        ]
        if len(mates) > 0:
            out[i] = co[i, mates].mean()
    return out


if MONTECARLO_CONFIG["active"] and MC_ISOTOPES_AVAILABLE:
    print("\n" + "=" * 60)
    print("  BLOCK 6 — MONTE CARLO OF MEASUREMENT ERRORS")
    print("=" * 60)

    rng = np.random.default_rng(MONTECARLO_CONFIG["seed"])
    n_iter = MONTECARLO_CONFIG["n_iter"]
    n_samples = len(df)

    cs137_val = df[COL_CS137].values.astype(float)
    cs137_sig = df[COL_SIGMA_CS137].values.astype(float)
    i129_val = df[COL_I129].values.astype(float)
    i129_sig = df[COL_SIGMA_I129].values.astype(float)
    temp_val = (
        df[COL_TEMPERATURE].values.astype(float)
        if COL_TEMPERATURE in df.columns
        else np.zeros(n_samples)
    )
    sal_val = (
        df[COL_SALINITY].values.astype(float)
        if COL_SALINITY in df.columns
        else np.zeros(n_samples)
    )
    # Depth, latitude and longitude are not perturbed (no error column).
    temp_sig = (
        df[COL_SIGMA_TEMP].values.astype(float)
        if MC_TS_AVAILABLE
        else np.zeros(n_samples)
    )
    sal_sig = (
        df[COL_SIGMA_SAL].values.astype(float)
        if MC_TS_AVAILABLE
        else np.zeros(n_samples)
    )

    BASE_VALS = base_values(df)

    def _cluster_perturbed(cs, i129, t, s):
        vals = dict(BASE_VALS)
        vals["Cs137"], vals["I129"], vals["ratio"] = cs, i129, i129 / cs
        if "Temperature" in vals:
            vals["Temperature"] = t
        if "Salinity" in vals:
            vals["Salinity"] = s
        Xr, _, _ = build_X_raw(vals)
        Xp = apply_scaling_and_weights(Xr, scaler, WEIGHT_VECTOR)
        rule_p = apply_rules(vals)  # the rules are perturbed too
        labels_p = KMeans(
            n_clusters=k,
            n_init=CLUSTER_CONFIG["kmeans_n_init"],
            random_state=CLUSTER_CONFIG["seed"],
        ).fit_predict(Xp[rule_p < 0])
        return combine(labels_p, rule_p)

    # Control: without perturbation it must reproduce the official result exactly.
    labels_control = _cluster_perturbed(cs137_val, i129_val, temp_val, sal_val)
    ari_control = adjusted_rand_score(labels, labels_control)
    print(
        f"  Control (zero perturbation): ARI with the official one = {ari_control:.3f} "
        f"{'✓' if ari_control > 0.999 else '⚠ it should be 1.000'}"
    )

    print(
        f"  Mean relative error: Cs137 = "
        f"{np.mean(cs137_sig / cs137_val) * 100:.1f}%, I129 = {np.mean(i129_sig / i129_val) * 100:.1f}%"
    )
    if MC_TS_AVAILABLE:
        print(
            f"  Mean error: T = {temp_sig.mean():.3f} °C, S = {sal_sig.mean():.3f} PSU"
        )
    print(
        f"  {n_iter} iterations, k={k}, same seed and n_init as the official result.\n"
    )

    coassociation = np.zeros((n_samples, n_samples))
    for it in range(n_iter):
        cs_p = np.clip(rng.normal(cs137_val, cs137_sig), 1e-30, None)
        i_p = np.clip(rng.normal(i129_val, i129_sig), 1e-30, None)
        t_p = rng.normal(temp_val, temp_sig) if MC_TS_AVAILABLE else temp_val
        s_p = (
            np.clip(rng.normal(sal_val, sal_sig), 0, None)
            if MC_TS_AVAILABLE
            else sal_val
        )
        _update_coassociation(
            coassociation, _cluster_perturbed(cs_p, i_p, t_p, s_p)
        )
        if (it + 1) % 50 == 0:
            print(f"  ... {it + 1}/{n_iter} iterations")
    coassociation /= n_iter

    robustness = _robustness(coassociation, labels)
    df["robustness_MC"] = robustness
    print(f"\n  Mean robustness: {np.nanmean(robustness):.3f}")
    weak = df.loc[
        df["robustness_MC"] < 0.5, [COL_SAMPLE, "cluster_id", "robustness_MC"]
    ]
    print("  Samples with robustness < 0.5:")
    print(
        weak.sort_values("robustness_MC").to_string(index=False)
        if len(weak)
        else "  (none)"
    )

    fig_rob, ax = plt.subplots(figsize=(9, 6))
    ax.hist(
        robustness[~np.isnan(robustness)],
        bins=20,
        color="#8e44ad",
        alpha=0.75,
        edgecolor="white",
    )
    ax.axvline(
        0.5,
        color="#e74c3c",
        ls="--",
        lw=1.5,
        label="Reference threshold (0.5)",
    )
    ax.set_xlabel("Robustness against measurement errors (0-1)")
    ax.set_ylabel("Number of samples")
    ax.set_title(
        f"Robustness of the cluster assignment ({n_iter} MC iterations)",
        fontweight="bold",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_rob.savefig(
        OUTPUT_DIR / "mc_robustness.png",
        dpi=PLOT_CONFIG["dpi"],
        bbox_inches="tight",
    )
    print("\n  [Saved] mc_robustness.png")
    if PLOT_CONFIG["show"]:
        plt.show()
    plt.close(fig_rob)
    MC_DONE = True
else:
    print("\n[Block 6] Monte Carlo OFF (settings or missing Sigma columns).")
    df["robustness_MC"] = np.nan
    MC_DONE = False


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 7 — FIGURES  ████
# ═════════════════════════════════════════════════════════════════════════════


def _cluster_palette(ids, name):
    if name == "auto":
        name = "tab10" if len(ids) <= 10 else "tab20"
    cmap = plt.get_cmap(name)
    if (
        name == "tab20"
    ):  # first the 10 dark tones, then the light ones (avoids similar pairs in a row)
        order = list(range(0, 20, 2)) + list(range(1, 20, 2))
        return {cid: cmap(order[i % 20]) for i, cid in enumerate(ids)}
    return {cid: cmap(i % cmap.N) for i, cid in enumerate(ids)}


cluster_color = _cluster_palette(cluster_ids, PLOT_CONFIG["palette"])


def save_fig(fig, name):
    exts = (["png"] if PLOT_CONFIG["save_png"] else []) + (
        ["pdf"] if PLOT_CONFIG["save_pdf"] else []
    )
    for ext in exts:
        fig.savefig(
            OUTPUT_DIR / f"{name}.{ext}",
            dpi=PLOT_CONFIG["dpi"],
            bbox_inches="tight",
        )
    print(f"  [Saved] {name}")


MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
if COL_REGION in df.columns and not df[COL_REGION].dropna().empty:
    REGIONS = sorted(df[COL_REGION].dropna().unique().tolist())
    REGION_MARKER = {
        r: MARKERS[i % len(MARKERS)] for i, r in enumerate(REGIONS)
    }
else:
    REGIONS, REGION_MARKER = ["_all_"], {}


def plot_by_cluster_and_region(ax, df, col_x, col_y):
    s, alpha = PLOT_CONFIG["marker_size"], PLOT_CONFIG["alpha"]
    h_cl = []
    for cid in sorted(df["cluster_id"].unique()):
        color = cluster_color.get(cid, "gray")
        for region in REGIONS:
            if region == "_all_":
                mask, marker = df["cluster_id"] == cid, "o"
            else:
                mask = (df["cluster_id"] == cid) & (df[COL_REGION] == region)
                marker = REGION_MARKER[region]
            if mask.sum():
                ax.scatter(
                    df.loc[mask, col_x],
                    df.loc[mask, col_y],
                    color=color,
                    marker=marker,
                    s=s,
                    alpha=alpha,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
        h_cl.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color,
                markersize=9,
                label=CLUSTER_NAME[cid],
            )
        )
    h_reg = (
        []
        if REGIONS == ["_all_"]
        else [
            Line2D(
                [0],
                [0],
                marker=REGION_MARKER[r],
                color="gray",
                markerfacecolor="none",
                markersize=9,
                linestyle="None",
                label=str(r),
            )
            for r in REGIONS
        ]
    )
    return h_cl, h_reg


# ── Fig. 01: choice of k ─────────────────────────────────────────────────────
if CLUSTER_CONFIG["k_scan"] and ks:
    fig1, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(23, 5))
    ax1.plot(ks, inertias, "o-", color="#2980b9", lw=2)
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow method", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax2.plot(ks, silhouettes, "s-", color="#27ae60", lw=2)
    ax2.axvline(k, color="#e74c3c", ls="--", label=f"k used = {k}")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Silhouette")
    ax2.set_title("Silhouette by k", fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax3.plot(ks, bics, "D-", color="#8e44ad", lw=2)
    ax3.axvline(k, color="#e74c3c", ls="--", label=f"k used = {k}")
    ax3.set_xlabel("k")
    ax3.set_ylabel("BIC (GMM)")
    ax3.set_title("BIC by k (lowest = best)", fontweight="bold")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax4.plot(
        ks,
        [e[0] for e in stab],
        "o-",
        color="#16a085",
        lw=2,
        label="ARI between seeds",
    )
    ax4.plot(
        ks,
        [e[1] for e in stab],
        "s-",
        color="#d35400",
        lw=2,
        label="Bootstrap ARI",
    )
    ax4.axvline(k, color="#e74c3c", ls="--", label=f"k used = {k}")
    ax4.set_ylim(0, 1.05)
    ax4.set_xlabel("k")
    ax4.set_ylabel("ARI")
    ax4.set_title("Stability by k (high = reproducible)", fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    fig1.suptitle("Choice of k", fontweight="bold")
    plt.tight_layout()
    save_fig(fig1, "01_k_selection")
    if PLOT_CONFIG["show"]:
        plt.show()
    plt.close(fig1)

# ── Fig. 02: isotope space with error bars ───────────────────────────────────
fig2 = plt.figure(figsize=(9.5, 8))
ax = fig2.add_axes([0.12, 0.25, 0.62, 0.65])
COL_X2 = COLUMN_OF[X_FIG2]
col_sig_x = COL_SIGMA_RATIO if X_FIG2 == "ratio" else COL_SIGMA_I129
if COL_SIGMA_CS137 in df.columns and col_sig_x in df.columns:
    for cid in cluster_ids:
        m = df["cluster_id"] == cid
        ax.errorbar(
            df.loc[m, COL_X2],
            df.loc[m, COL_CS137],
            xerr=pd.to_numeric(df.loc[m, col_sig_x], errors="coerce").abs(),
            yerr=df.loc[m, COL_SIGMA_CS137].abs(),
            fmt="none",
            ecolor=cluster_color[cid],
            elinewidth=0.6,
            alpha=0.4,
            zorder=2,
        )
h_cl, h_reg = plot_by_cluster_and_region(ax, df, COL_X2, COL_CS137)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(
    LABEL_OF[X_FIG2]
    + ("  (at/at)" if X_FIG2 == "ratio" else f"  [{CONC_UNIT}]")
)
ax.set_ylabel(f"¹³⁷Cs  [{CONC_UNIT}]")
ax.set_title(f"¹³⁷Cs vs {LABEL_OF[X_FIG2]} (with error bars)")
ax.legend(
    handles=h_cl,
    fontsize=7,
    loc="upper left",
    bbox_to_anchor=(1.02, 1.0),
    title="Cluster",
)
ax.grid(True, which="both", alpha=0.3)
if h_reg:
    fig2.legend(
        handles=h_reg,
        loc="lower center",
        ncol=min(len(h_reg), 8),
        fontsize=7.5,
        title="Region",
        bbox_to_anchor=(0.5, 0.02),
    )
save_fig(fig2, "02_isotope_space_with_errors")
if PLOT_CONFIG["show"]:
    plt.show()
plt.close(fig2)

# ── Fig. 03: 2D PCA ──────────────────────────────────────────────────────────
fig3, ax = plt.subplots(figsize=(12, 8.5))
h3, r3 = plot_by_cluster_and_region(ax, df, "pca_x", "pca_y")
for cid in cluster_ids:
    m = df["cluster_id"] == cid
    ax.scatter(
        df.loc[m, "pca_x"].mean(),
        df.loc[m, "pca_y"].mean(),
        c=[cluster_color[cid]],
        marker="X",
        s=200,
        zorder=5,
        edgecolors="black",
        lw=0.8,
    )
ax.set_xlabel(f"PC1 ({_var_exp[0]*100:.0f} %)")
ax.set_ylabel(f"PC2 ({_var_exp[1]*100:.0f} %)")
ax.set_title(
    f"2D PCA projection of the {N_FEATURES} weighted variables",
    fontweight="bold",
)
ax.legend(handles=h3, fontsize=7, loc="best", title="Cluster")
ax.grid(True, alpha=0.3)
if r3:
    fig3.legend(
        handles=r3,
        loc="lower center",
        ncol=min(len(r3), 8),
        fontsize=7.5,
        title="Region",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig3.subplots_adjust(bottom=0.20)
save_fig(fig3, "03_pca_features")
if PLOT_CONFIG["show"]:
    plt.show()
plt.close(fig3)

# ── Figs. 04-10: distribution of each variable by cluster ───────────────────
violin_palette = {SHORT_NAME[cid]: cluster_color[cid] for cid in cluster_ids}
VIOLIN_ORDER = [SHORT_NAME[c] for c in cluster_ids]
violins = [
    (COL_CS137, True, f"log$_{{10}}$(¹³⁷Cs, {CONC_UNIT})", "¹³⁷Cs", "Cs137"),
    (COL_I129, True, f"log$_{{10}}$(¹²⁹I, {CONC_UNIT})", "¹²⁹I", "I129"),
    (COL_RATIO, True, "log$_{10}$(¹²⁹I/¹³⁷Cs)", "Ratio ¹²⁹I/¹³⁷Cs", "ratio"),
    (COL_TEMPERATURE, False, "Temperature (°C)", "Temperature", "temperature"),
    (COL_SALINITY, False, "Salinity (PSU)", "Salinity", "salinity"),
    (COL_DEPTH, True, "log$_{10}$(Depth, m)", "Depth", "depth"),
    (COL_LAT, False, "Latitude (°N)", "Latitude", "latitude"),
]
violins = [v for v in violins if v[0] in df.columns]
for n_fig, (col, is_log, ylabel, title, file_name) in enumerate(
    violins, start=4
):
    fig, ax = plt.subplots(figsize=(11, 6))
    dfp = df.copy()
    dfp["y"] = np.log10(dfp[col].clip(lower=1e-30)) if is_log else dfp[col]
    dfp["Cluster"] = dfp["cluster_id"].map(SHORT_NAME)
    sns.violinplot(
        data=dfp,
        x="Cluster",
        y="y",
        hue="Cluster",
        palette=violin_palette,
        inner="box",
        ax=ax,
        cut=0,
        legend=False,
        order=VIOLIN_ORDER,
    )
    ax.set_xlabel("Cluster")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} by cluster", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig(fig, f"{n_fig:02d}_{file_name}_by_cluster")
    if PLOT_CONFIG["show"]:
        plt.show()
    plt.close(fig)

# ── Fig. 11: MC robustness by cluster ───────────────────────────────────────
if MC_DONE:
    fig11, ax = plt.subplots(figsize=(11, 6))
    dfp = df.copy()
    dfp["Cluster"] = dfp["cluster_id"].map(SHORT_NAME)
    sns.boxplot(
        data=dfp,
        x="Cluster",
        y="robustness_MC",
        hue="Cluster",
        palette=violin_palette,
        ax=ax,
        legend=False,
        order=VIOLIN_ORDER,
    )
    ax.axhline(0.5, color="#e74c3c", ls="--", lw=1.2, label="Threshold (0.5)")
    ax.set_ylabel("Robustness against measurement error (0-1)")
    ax.set_title("Monte Carlo robustness by cluster", fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig(fig11, "11_mc_robustness_by_cluster")
    if PLOT_CONFIG["show"]:
        plt.show()
    plt.close(fig11)


# ── Fig. 12: cluster maps with coastlines (all samples and by layer) ────────
#   Needs cartopy (pip install cartopy  or  conda install -c conda-forge cartopy).
#   The first time it downloads the Natural Earth coastlines (needs internet).
#   If cartopy is not installed, maps are drawn without coastlines (latitude vs longitude).
MAP_LAYERS = [  # (minimum depth, maximum depth, title); both ends included
    (0, 50, "0–50 m"),
    (100, 300, "100–300 m"),
    (301, 1000, "300–1000 m"),
    (1001, None, "> 1000 m"),
]

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print(
        "⚠ WARNING: cartopy is not installed -> maps without coastlines. "
        "Install it with 'pip install cartopy' or 'conda install -c conda-forge cartopy'."
    )


def _cluster_map(sub, title, fig_name):
    if HAS_CARTOPY:
        proj = ccrs.NorthPolarStereo(central_longitude=180)
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        # Same frame in every map: rectangle containing ALL samples + margin
        _p = proj.transform_points(
            ccrs.PlateCarree(),
            df[COL_LON].values.astype(float),
            df[COL_LAT].values.astype(float),
        )
        _x0, _x1, _y0, _y1 = (
            _p[:, 0].min(),
            _p[:, 0].max(),
            _p[:, 1].min(),
            _p[:, 1].max(),
        )
        _m = 0.08 * max(_x1 - _x0, _y1 - _y0)
        ax.set_xlim(_x0 - _m, _x1 + _m)
        ax.set_ylim(_y0 - _m, _y1 + _m)
        ax.add_feature(
            cfeature.LAND.with_scale("50m"),
            facecolor="#e8e4da",
            edgecolor="none",
            zorder=0,
        )
        ax.add_feature(
            cfeature.COASTLINE.with_scale("50m"),
            linewidth=0.5,
            edgecolor="#555555",
            zorder=1,
        )
        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.4,
            color="gray",
            alpha=0.5,
            linestyle="--",
        )
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        kw = {"transform": ccrs.PlateCarree()}
    else:
        fig, ax = plt.subplots(figsize=(11, 8))
        ax.set_xlabel("Longitude (°E, 0-360)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, alpha=0.3)
        kw = {}
    lon = (
        sub[COL_LON].values
        if HAS_CARTOPY
        else np.mod(sub[COL_LON].values, 360.0)
    )
    h_cl = []
    for cid in sorted(sub["cluster_id"].unique()):
        color = cluster_color.get(cid, "gray")
        for region in REGIONS:
            if region == "_all_":
                m, marker = (sub["cluster_id"] == cid).values, "o"
            else:
                m = (
                    (sub["cluster_id"] == cid) & (sub[COL_REGION] == region)
                ).values
                marker = REGION_MARKER[region]
            if m.sum():
                ax.scatter(
                    lon[m],
                    sub[COL_LAT].values[m],
                    color=color,
                    marker=marker,
                    s=PLOT_CONFIG["marker_size"],
                    edgecolors="black",
                    linewidths=0.4,
                    zorder=3,
                    **kw,
                )
        h_cl.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color,
                markeredgecolor="black",
                markersize=9,
                label=CLUSTER_NAME[cid],
            )
        )
    h_reg = (
        []
        if REGIONS == ["_all_"]
        else [
            Line2D(
                [0],
                [0],
                marker=REGION_MARKER[r],
                color="gray",
                markerfacecolor="none",
                markersize=9,
                linestyle="None",
                label=str(r),
            )
            for r in REGIONS
            if (sub[COL_REGION] == r).any()
        ]
    )
    ax.set_title(f"{title}  (n = {len(sub)})", fontweight="bold")
    leg = ax.legend(
        handles=h_cl,
        fontsize=7.5,
        loc="upper left",
        bbox_to_anchor=(1.04, 1.0),
        title="Cluster",
    )
    if h_reg:
        ax.add_artist(leg)
        ax.legend(
            handles=h_reg,
            fontsize=7.5,
            loc="lower left",
            bbox_to_anchor=(1.04, 0.0),
            title="Region",
        )
    save_fig(fig, fig_name)
    if PLOT_CONFIG["show"]:
        plt.show()
    plt.close(fig)


if COL_LAT in df.columns and COL_LON in df.columns:
    _cluster_map(
        df, "Geographical distribution of the clusters", "12_cluster_map"
    )
    _z = df[COL_DEPTH]
    _used = np.zeros(len(df), bool)
    for i_c, (zmin, zmax, layer_title) in enumerate(MAP_LAYERS):
        m = (_z >= zmin) & ((_z <= zmax) if zmax is not None else True)
        _used |= m.values
        if m.any():
            layer_name = (
                layer_title.replace(" ", "")
                .replace(">", "over_")
                .replace("–", "-")
            )
            _cluster_map(
                df[m],
                f"Clusters at {layer_title}",
                f"12{'abcdefgh'[i_c]}_map_{layer_name}",
            )
    if (~_used).any():
        print(
            "  ⚠ Samples that are not in any layer of MAP_LAYERS: "
            + ", ".join(
                f"{a}@{z:g}m"
                for a, z in zip(
                    df.loc[~_used, COL_SAMPLE], df.loc[~_used, COL_DEPTH]
                )
            )
        )


# %% ══════════════════════════════════════════════════════════════════════════
#    ████  BLOCK 8 — EXPORT TO EXCEL  ████
# ═════════════════════════════════════════════════════════════════════════════

results_path = OUTPUT_DIR / f"clustering_results_{SUFFIX}.xlsx"
with pd.ExcelWriter(results_path, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Sample_results", index=False)

    agg = {"n_samples": ("cluster_id", "count")}
    for v, col in COLUMN_OF.items():
        if col in df.columns:
            agg[f"{v}_median"] = (col, "median")
    agg["ratio_min"] = (COL_RATIO, "min")
    agg["ratio_max"] = (COL_RATIO, "max")
    agg["robustness_MC_mean"] = ("robustness_MC", "mean")
    df.groupby(["cluster_id", "cluster_name"]).agg(
        **agg
    ).reset_index().to_excel(writer, sheet_name="Cluster_summary", index=False)

    rows = [
        {"Parameter": a, "Value": str(b)} for a, b in CLUSTER_CONFIG.items()
    ]
    rows += [
        {"Parameter": "k used", "Value": str(k)},
        {"Parameter": "features", "Value": str(FEATURES)},
        {"Parameter": "active variables", "Value": str(ACTIVE_VARS)},
        {"Parameter": "VARIABLES (full settings)", "Value": str(VARIABLES)},
        {"Parameter": "LONGITUDE_MODE", "Value": LONGITUDE_MODE},
        {
            "Parameter": "active RULES",
            "Value": str([(r["name"], r["condition"]) for r in ACTIVE_RULES]),
        },
        {"Parameter": "scaling", "Value": "MinMax (0-1) + weights"},
        {"Parameter": "WEIGHTS_MODE", "Value": WEIGHTS_MODE},
        {
            "Parameter": "learned weights (sum 1)",
            "Value": (
                ""
                if LEARNED_WEIGHTS is None
                else str(
                    dict(zip(FEATURES, LEARNED_WEIGHTS.round(4).tolist()))
                )
            ),
        },
        {
            "Parameter": "weights per column",
            "Value": str(dict(zip(FEATURES, WEIGHT_VECTOR.tolist()))),
        },
        {"Parameter": "silhouette", "Value": f"{sil:.4f}"},
        {
            "Parameter": "ARI with manual groups",
            "Value": "" if MANUAL_ARI is None else f"{MANUAL_ARI:.3f}",
        },
        {"Parameter": "davies_bouldin", "Value": f"{db:.4f}"},
        {
            "Parameter": "mean ARI between seeds (k fixed)",
            "Value": f"{ari_off_diagonal.mean():.3f}",
        },
        {
            "Parameter": "median bootstrap ARI",
            "Value": f"{np.median(ari_boot):.3f}",
        },
    ]
    rows += [
        {"Parameter": a, "Value": str(b)} for a, b in MONTECARLO_CONFIG.items()
    ]
    pd.DataFrame(rows).to_excel(writer, sheet_name="Settings", index=False)

    if ks:
        pd.DataFrame(
            {
                "k": ks,
                "inertia": inertias,
                "silhouette": silhouettes,
                "BIC": bics,
                "ARI_seeds": [e[0] for e in stab],
                "ARI_bootstrap": [e[1] for e in stab],
            }
        ).to_excel(writer, sheet_name="k_selection", index=False)
    if k_by_seed:
        pd.DataFrame(
            {
                "seed": list(k_by_seed),
                "k_best": list(k_by_seed.values()),
                "silhouette": list(sil_by_seed.values()),
            }
        ).to_excel(writer, sheet_name="k_by_seed", index=False)
    pd.DataFrame(ari_matrix, index=seed_list, columns=seed_list).to_excel(
        writer, sheet_name="ARI_seeds_k_fixed"
    )
    pd.DataFrame({"ARI_bootstrap": ari_boot}).to_excel(
        writer, sheet_name="ARI_bootstrap", index=False
    )
    _loadings.to_excel(writer, sheet_name="PCA_loadings")
    if MANUAL_TABLE is not None:
        MANUAL_TABLE.to_excel(writer, sheet_name="Manual_group_validation")
    if MC_DONE:
        pd.DataFrame(
            coassociation, index=df[COL_SAMPLE], columns=df[COL_SAMPLE]
        ).to_excel(writer, sheet_name="MC_coassociation")

print(f"\n[Export] ✓ Results saved in: {results_path}")

print("\n" + "═" * 60)
print("  FINAL SUMMARY")
print("═" * 60)
print(f"  Samples analysed             : {len(df)}")
print(f"  Active variables             : {ACTIVE_VARS}")
print(f"  Clustering columns           : {FEATURES}")
print(
    f"  Weights per column           : {dict(zip(FEATURES, WEIGHT_VECTOR.tolist()))}"
)
print(f"  Weights mode                 : {WEIGHTS_MODE}")
print(f"  k                            : {k}")
print(f"  Silhouette / Davies-Bouldin  : {sil:.4f} / {db:.4f}")
print(f"  Mean ARI between seeds       : {ari_off_diagonal.mean():.3f}")
if MANUAL_ARI is not None:
    print(f"  ARI with manual groups (Fig. 4): {MANUAL_ARI:.3f}")
print(f"  Bootstrap ARI (median)       : {np.median(ari_boot):.3f}")
if MC_DONE:
    print(f"  Mean MC robustness           : {np.nanmean(robustness):.3f}")
print("═" * 60)
