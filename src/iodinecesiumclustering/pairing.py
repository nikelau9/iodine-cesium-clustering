"""Pair I-129 and Cs-137 measurements taken on the same MARIS sample."""

import pandas as pd


def pair_measurements(i129: pd.DataFrame, cs137: pd.DataFrame) -> pd.DataFrame:
    """Join I-129 and Cs-137 measurements that share the same sampleId.

    Only samples with both nuclides are kept. Columns that exist in both
    tables get the suffixes "_i129" and "_cs137".

    Parameters
    ----------
    i129 : pd.DataFrame
        I-129 measurements, with a "sampleId" column.
    cs137 : pd.DataFrame
        Cs-137 measurements, with a "sampleId" column.

    Returns
    -------
    pd.DataFrame
        One row per I-129/Cs-137 pair.
    """
    return pd.merge(
        i129,
        cs137,
        on="sampleId",
        how="inner",
        suffixes=("_i129", "_cs137"),
    )
