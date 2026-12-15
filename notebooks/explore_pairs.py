"""Explore the I-129/Cs-137 pairs before cleaning them."""

# %% 0. Settings
from pathlib import Path

import pandas as pd

PAIRS = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "pairs.csv"
)

pairs = pd.read_csv(PAIRS)
print("Pairs:", pairs.shape)
print(pairs.columns.tolist())

# %% 1. Units and detection
for column in ["unit_i129", "unit_cs137", "detection_i129", "detection_cs137"]:
    print(f"\n{column}:")
    print(pairs[column].value_counts(dropna=False))

# %% 2. Ranges of activities and depth
print(
    pairs[
        [
            "activity_i129",
            "uncertanity_i129",
            "activity_cs137",
            "uncertanity_cs137",
            "sampleDepth_i129",
            "sampleDepth_cs137",
        ]
    ].describe()
)

# %% 3. Missing values
print(
    pairs[
        [
            "salinity_i129",
            "temperature_i129",
            "salinity_cs137",
            "temperature_cs137",
        ]
    ]
    .isna()
    .sum()
)

# %% 4. Same place and date in both measurements?
for column in ["latitude", "longitude", "begPeriod", "sampleDepth"]:
    same = (pairs[f"{column}_i129"] == pairs[f"{column}_cs137"]).all()
    print(f"{column} identical in both: {same}")
