"""Clean paired I-129/Cs-137 measurements before analysis."""

import pandas as pd

# Columns that describe the sample, not the measurement:
# they are the same for I-129 and Cs-137, so we keep only one copy.
SHARED = ["begPeriod", "samplingYear", "latitude", "longitude", "sampleDepth",
          "areaName", "station", "salinity", "temperature"]

VALID_UNIT = "Bq/m3"


def clean_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep detected pairs in Bq/m3 and remove duplicated sample columns.

    Parameters
    ----------
    pairs : pd.DataFrame
        Output of pair_measurements, with "_i129" and "_cs137" suffixes.

    Returns
    -------
    pd.DataFrame
        Clean pairs: one copy of the sample columns (latitude, salinity...)
        and the activity, uncertainty, unit and detection of each nuclide.

    Raises
    ------
    ValueError
        If any unit is not Bq/m3.
    """
    # 1. Keep only pairs where both nuclides were detected
    detected = (pairs["detection_i129"] == "=") & (pairs["detection_cs137"] == "=")
    clean = pairs[detected].copy()

    # 2. Check units
    for column in ["unit_i129", "unit_cs137"]:
        wrong = set(clean[column].unique()) - {VALID_UNIT}
        if wrong:
            raise ValueError(f"{column} has units other than {VALID_UNIT}: {wrong}")

    # 3. Remove duplicated sample columns and the nuclide names
    duplicates = [f"{name}_cs137" for name in SHARED]
    clean = clean.drop(columns=duplicates + ["nuSymbol_i129", "nuSymbol_cs137"])

    # 4. Remove the "_i129" suffix from the sample columns
    clean = clean.rename(columns={f"{name}_i129": name for name in SHARED})

    return clean.reset_index(drop=True)

