"""Download MARIS measurements for several nuclides, one year at a time."""

import pandas as pd

from maris_explorer.api import download_measurements
from maris_explorer.download import MarisDownloadError
from maris_explorer.query import MarisQuery


def get_measurements(
    sample_type: str,
    nuclides: list[str],
    start_year: int,
    end_year: int,
    *,
    lat_min: float = -90,
    lat_max: float = 90,
    lon_min: float = -180,
    lon_max: float = 180,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Download MARIS measurements for several nuclides, year by year.

    Large requests make the MARIS server fail, so each nuclide and year is
    downloaded separately. A year that fails is reported and skipped.
    """
    tables = []
    failures = []

    for nuclide in nuclides:
        for year in range(start_year, end_year + 1):
            query = MarisQuery(
                sample_type,
                nuclide,
                year,
                year,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
            )
            try:
                table = download_measurements(query)
            except MarisDownloadError as error:
                print(f"{nuclide} {year}: FAILED ({error})")
                failures.append((nuclide, year))
                continue

            print(f"{nuclide} {year}: {len(table)} rows")
            if not table.empty:
                tables.append(table)

    if failures:
        print(f"\n{len(failures)} downloads failed: {failures}")

    if not tables:
        return pd.DataFrame(columns=columns)

    data = pd.concat(tables, ignore_index=True)
    if columns is not None:
        data = data.reindex(columns=columns)
    return data
