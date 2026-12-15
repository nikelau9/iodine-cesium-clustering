"""Tests for the automatic variable weights (weighted k-means)."""

import numpy as np
import pytest

from iodinecesiumclustering.weighting import column_multipliers, learn_weights


def two_groups(seed=0):
    """Column 0 separates two groups, column 1 is noise, column 2 is constant."""
    rng = np.random.default_rng(seed)
    signal = np.r_[rng.normal(0.1, 0.02, 30), rng.normal(0.9, 0.02, 30)]
    noise = rng.uniform(0, 1, 60)
    constant = np.full(60, 0.5)
    return np.column_stack([signal, noise, constant])


def test_weights_add_up_to_one():
    weights, _ = learn_weights(two_groups(), k=2)
    assert weights.sum() == pytest.approx(1.0)


def test_signal_gets_more_weight_than_noise():
    weights, _ = learn_weights(two_groups(), k=2)
    assert weights[0] > weights[1]


def test_constant_variable_gets_zero_weight():
    weights, _ = learn_weights(two_groups(), k=2)
    assert weights[2] == 0


def test_groups_are_found():
    _, labels = learn_weights(two_groups(), k=2)
    assert len(set(labels[:30])) == 1
    assert len(set(labels[30:])) == 1
    assert labels[0] != labels[-1]


def test_same_seed_same_result():
    w1, l1 = learn_weights(two_groups(), k=2, seed=3)
    w2, l2 = learn_weights(two_groups(), k=2, seed=3)
    assert np.allclose(w1, w2)
    assert (l1 == l2).all()


def test_beta_must_be_greater_than_one():
    with pytest.raises(ValueError):
        learn_weights(two_groups(), k=2, beta=1.0)


def test_column_multipliers():
    assert column_multipliers(
        np.array([0.25, 0.0]), beta=2.0
    ) == pytest.approx([0.25, 0.0])
    assert column_multipliers(np.array([0.25]), beta=4.0) == pytest.approx(
        [0.0625]
    )
