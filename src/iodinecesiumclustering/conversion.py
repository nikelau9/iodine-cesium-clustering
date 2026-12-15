"""Convert MARIS I-129/Cs-137 pairs to the format of the own data (atoms per kg)."""

import numpy as np
import pandas as pd

from iodinecesiumclustering.decay import HALF_LIFE_YEARS, decay_correct

SECONDS_PER_YEAR = 365.25 * 24 * 3600
SEAWATER_DENSITY = 1025.0  # kg/m3

# Column names of the own Excel file (after pandas renames repeated "Sigma" columns).
OWN_COLUMNS = {
    "sample": "Sample number",
    "cs137": "137Cs concentration",
    "i129": "129I concentration",
    "ratio": "129I/137Cs at/at",
    "sigma_i129": "Sigma",
    "sigma_cs137": "Sigma.2",
    "sigma_ratio": "Sigma.3",
    "lat": "Latitude",
    "lon": "Longitude",
    "region": "Region",
    "temperature": "Temperature_C_CTD",
    "salinity": "Salinity_PSU_CTD",
    "depth": "Depth",
    "date": "Sampling date",
    "source": "Source",
}


def bq_m3_to_atoms_kg(
    activity: pd.Series | float,
    half_life_years: float,
    density: float = SEAWATER_DENSITY,
) -> pd.Series | float:
    """Convert an activity concentration in Bq/m3 to atoms per kg of seawater.

    Uses A = lambda * N, so N = A / lambda (atoms per m3), and divides by the
    seawater density (kg/m3).
    """
    decay_constant = np.log(2) / (half_life_years * SECONDS_PER_YEAR)  # 1/s
    return activity / decay_constant / density


def maris_to_own_format(
    pairs: pd.DataFrame,
    decay_date: str | None = None,
    columns: dict[str, str] = OWN_COLUMNS,
) -> pd.DataFrame:
    """Convert clean MARIS pairs (Bq/m3) to the columns and units of the own data.

    Parameters
    ----------
    pairs : pd.DataFrame
        Output of clean_pairs: activity_i129, uncertanity_i129, activity_cs137,
        uncertanity_cs137 (Bq/m3, at the sampling date), begPeriod, latitude,
        longitude, sampleDepth, areaName, salinity, temperature, sampleId.
    decay_date : str or None
        None keeps Cs-137 at the sampling date. A date such as "2026-12-15"
        corrects Cs-137 (value and error) to that date.
    columns : dict
        Names of the output columns (see OWN_COLUMNS).

    Returns
    -------
    pd.DataFrame
        One row per pair, in atoms/kg, with the ratio in atoms/atoms and its
        error propagated from both isotopes. Column "Source" is "MARIS".

    Raises
    ------
    ValueError
        If any unit is not Bq/m3.
    """
    for column in ["unit_i129", "unit_cs137"]:
        wrong = set(pairs[column].unique()) - {"Bq/m3"}
        if wrong:
            raise ValueError(f"{column} has units other than Bq/m3: {wrong}")

    cs_bq = pairs["activity_cs137"]
    cs_sigma_bq = pairs["uncertanity_cs137"]
    if decay_date is not None:
        factor = decay_correct(
            1, pairs["begPeriod"], HALF_LIFE_YEARS["Cs-137"], decay_date
        )
        cs_bq = cs_bq * factor
        cs_sigma_bq = cs_sigma_bq * factor

    cs = bq_m3_to_atoms_kg(cs_bq, HALF_LIFE_YEARS["Cs-137"])
    cs_sigma = bq_m3_to_atoms_kg(cs_sigma_bq, HALF_LIFE_YEARS["Cs-137"])
    i129 = bq_m3_to_atoms_kg(pairs["activity_i129"], HALF_LIFE_YEARS["I-129"])
    i129_sigma = bq_m3_to_atoms_kg(
        pairs["uncertanity_i129"], HALF_LIFE_YEARS["I-129"]
    )

    ratio = i129 / cs
    ratio_sigma = ratio * np.sqrt(
        (i129_sigma / i129) ** 2 + (cs_sigma / cs) ** 2
    )

    return pd.DataFrame(
        {
            columns["sample"]: "MARIS-" + pairs["sampleId"].astype(str),
            columns["cs137"]: cs,
            columns["i129"]: i129,
            columns["ratio"]: ratio,
            columns["sigma_i129"]: i129_sigma,
            columns["sigma_cs137"]: cs_sigma,
            columns["sigma_ratio"]: ratio_sigma,
            columns["lat"]: pairs["latitude"],
            columns["lon"]: pairs["longitude"],
            columns["region"]: pairs["areaName"],
            columns["temperature"]: pairs["temperature"],
            columns["salinity"]: pairs["salinity"],
            columns["depth"]: pairs["sampleDepth"],
            columns["date"]: pairs["begPeriod"],
            columns["source"]: "MARIS",
        }
    )
