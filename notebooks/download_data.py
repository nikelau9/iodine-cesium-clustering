from pathlib import Path

import pandas as pd

from iodinecesiumclustering.acquisition import get_measurements

COLUMNS = [
    "sampleId",  # to pair I-129 and Cs-137 from the same sample
    "nuSymbol",  # which nuclide each row is (I-129 or Cs-137)
    "begPeriod",  # sampling date, needed for the decay correction
    "samplingYear",
    "latitude",
    "longitude",
    "sampleDepth",
    "areaName",
    "station",
    "activity",
    "uncertanity",  # spelled like this in MARIS
    "unit",
    "detection",  # "=" is a measurement, "<" is a detection limit
    "salinity",  # only in some records
    "temperature",  # only in some records
]


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# %% 1. Get data

i129 = get_measurements("seawater", ["I-129"], 1990, 2025, columns=COLUMNS)


cs137 = get_measurements("seawater", ["Cs-137"], 1990, 2025, columns=COLUMNS)


# %% 2. Years with I-129, due to there are so many Cs-137 mesurements
years = sorted(i129["samplingYear"].unique())


# %% 3. Download Cs-137 in those years
cs137_tables = []
for year in years:
    table = get_measurements(
        "seawater", ["Cs-137"], year, year, columns=COLUMNS
    )
    cs137_tables.append(table)

cs137 = pd.concat(cs137_tables, ignore_index=True)


# %% 4. Save the raw data
i129.to_csv(RAW / "i129_seawater.csv", index=False)
cs137.to_csv(RAW / "cs137_seawater.csv", index=False)
print("Saved in", RAW)
