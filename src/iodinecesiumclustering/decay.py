"""Correct activities for radioactive decay to a common reference date."""

import pandas as pd

DAYS_PER_YEAR = 365.25

# Half-lives in years
HALF_LIFE_YEARS = {
    "Cs-137": 30.08,
    "I-129": 1.614e7,
}


def decay_correct(
    activity: pd.Series,
    sampling_date: pd.Series,
    half_life_years: float,
    reference_date: str,
) -> pd.Series:
    """Correct activities from their sampling date to a reference date.

    Uses A = A0 * 2 ** (-t / T_half), where t is the time in years
    between the sampling date and the reference date.

    Parameters
    ----------
    activity : pd.Series
        Activities at the sampling date.
    sampling_date : pd.Series
        Sampling dates (text in ISO format, e.g. "1992-08-23T00:00:00").
    half_life_years : float
        Half-life of the nuclide, in years.
    reference_date : str
        Date to correct to, e.g. "2026-12-15".

    Returns
    -------
    pd.Series
        Activities at the reference date.
    """
    dates = pd.to_datetime(sampling_date, format="ISO8601")
    years = (pd.Timestamp(reference_date) - dates).dt.days / DAYS_PER_YEAR
    return activity * 2 ** (-years / half_life_years)
