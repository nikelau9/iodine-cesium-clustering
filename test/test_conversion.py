"""Tests for the conversion of MARIS pairs to atoms per kg."""

import numpy as np
import pandas as pd
import pytest

from iodinecesiumclustering.conversion import (
    OWN_COLUMNS,
    bq_m3_to_atoms_kg,
    maris_to_own_format,
)


def make_pairs(**changes):
    """One fake clean pair in Bq/m3, like the output of clean_pairs."""
    data = {
        "sampleId": [17869],
        "begPeriod": ["1992-08-23T00:00:00"],
        "latitude": [72.5],
        "longitude": [65.0],
        "sampleDepth": [0.0],
        "areaName": ["Kara Sea"],
        "salinity": [33.0],
        "temperature": [np.nan],
        "activity_i129": [0.01],
        "uncertanity_i129": [0.001],
        "unit_i129": ["Bq/m3"],
        "activity_cs137": [8.1],
        "uncertanity_cs137": [0.4],
        "unit_cs137": ["Bq/m3"],
    }
    data.update(changes)
    return pd.DataFrame(data)


def test_one_bq_m3_of_cs137_in_atoms_kg():
    # N = T_half / ln2 / density = 30.08 y * 3.15576e7 s/y / 0.693 / 1025 kg/m3
    expected = 30.08 * 365.25 * 24 * 3600 / np.log(2) / 1025
    assert bq_m3_to_atoms_kg(1.0, 30.08) == pytest.approx(expected)
    assert bq_m3_to_atoms_kg(1.0, 30.08) == pytest.approx(1.336e6, rel=1e-3)


def test_output_has_own_columns_and_source():
    result = maris_to_own_format(make_pairs())
    assert set(OWN_COLUMNS.values()) == set(result.columns)
    assert result[OWN_COLUMNS["source"]].iloc[0] == "MARIS"
    assert result[OWN_COLUMNS["sample"]].iloc[0] == "MARIS-17869"


def test_ratio_is_iodine_over_cesium_atoms():
    result = maris_to_own_format(make_pairs()).iloc[0]
    ratio = result[OWN_COLUMNS["i129"]] / result[OWN_COLUMNS["cs137"]]
    assert result[OWN_COLUMNS["ratio"]] == pytest.approx(ratio)


def test_ratio_error_is_propagated():
    result = maris_to_own_format(make_pairs()).iloc[0]
    relative = np.sqrt(0.1**2 + (0.4 / 8.1) ** 2)
    expected = result[OWN_COLUMNS["ratio"]] * relative
    assert result[OWN_COLUMNS["sigma_ratio"]] == pytest.approx(expected)


def test_decay_date_none_keeps_sampling_date():
    without = maris_to_own_format(make_pairs())
    expected = bq_m3_to_atoms_kg(8.1, 30.08)
    assert without[OWN_COLUMNS["cs137"]].iloc[0] == pytest.approx(expected)


def test_decay_date_reduces_cs137_only():
    before = maris_to_own_format(make_pairs()).iloc[0]
    after = maris_to_own_format(make_pairs(), decay_date="2026-12-15").iloc[0]
    assert after[OWN_COLUMNS["cs137"]] / before[
        OWN_COLUMNS["cs137"]
    ] == pytest.approx(0.454, abs=0.001)
    assert after[OWN_COLUMNS["i129"]] == pytest.approx(
        before[OWN_COLUMNS["i129"]]
    )


def test_wrong_unit_raises():
    with pytest.raises(ValueError):
        maris_to_own_format(make_pairs(unit_cs137=["Bq/kg"]))
