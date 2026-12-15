"""Pair the raw I-129 and Cs-137 seawater data by sampleId and save the pairs."""

# %% 0. Settings
from pathlib import Path

import pandas as pd

from iodinecesiumclustering.pairing import pair_measurements
from iodinecesiumclustering.cleaning import clean_pairs
from iodinecesiumclustering.decay import HALF_LIFE_YEARS, decay_correct

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

# %% 1. Read the raw data
i129 = pd.read_csv(RAW / "i129_seawater.csv")
cs137 = pd.read_csv(RAW / "cs137_seawater.csv")
print("I-129:", i129.shape)
print("Cs-137:", cs137.shape)

# %% 2. Pair by sampleId
pairs = pair_measurements(i129, cs137)
print("Pairs:", pairs.shape)
print("Repeated sampleId in pairs:", pairs["sampleId"].duplicated().sum())

# %% 3. Where and when are the pairs
print(pairs["samplingYear_i129"].value_counts().sort_index())
print(pairs["areaName_i129"].value_counts())

# %% 3b. Clean
pairs = clean_pairs(pairs)
print("Clean pairs:", pairs.shape)

# %% 3c. Decay correction of Cs-137 to the reference date
REFERENCE_DATE = "2026-12-15"
ratio = decay_correct(
    1, pairs["begPeriod"], HALF_LIFE_YEARS["Cs-137"], REFERENCE_DATE
)
pairs["activity_cs137_ref"] = pairs["activity_cs137"] * ratio
pairs["uncertanity_cs137_ref"] = pairs["uncertanity_cs137"] * ratio
print(pairs[["samplingYear", "activity_cs137", "activity_cs137_ref"]].head())

# %% 4. Save
pairs.to_csv(PROCESSED / "pairs.csv", index=False)
print("Saved in", PROCESSED)
