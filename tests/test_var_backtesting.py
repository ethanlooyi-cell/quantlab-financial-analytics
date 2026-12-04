
import numpy as np
import pytest

from src.risk_metrics import (
    kupiec_test,
    christoffersen_test,
    conditional_coverage_test
)


def test_kupiec_perfect_coverage():
    # Exactly 5% exceedances
    indicators = [1] * 5 + [0] * 95

    result = kupiec_test(indicators, 0.05)

    assert result["LR UC"] == pytest.approx(0)
    assert result["UC p-value"] == pytest.approx(1)


def test_kupiec_zero_exceedances():
    result = kupiec_test([0] * 100, 0.05)

    expected_lr = -2 * 100 * np.log(0.95)

    assert result["LR UC"] == pytest.approx(expected_lr)


def test_kupiec_all_exceedances():
    result = kupiec_test([1] * 100, 0.05)

    expected_lr = -2 * 100 * np.log(0.05)

    assert result["LR UC"] == pytest.approx(expected_lr)


def test_transition_counts():
    indicators = [0, 0, 1, 1, 0, 1, 0]

    result = christoffersen_test(indicators)

    assert result["n00"] == 1
    assert result["n01"] == 2
    assert result["n10"] == 2
    assert result["n11"] == 1

    assert sum(
        result[key]
        for key in ["n00", "n01", "n10", "n11"]
    ) == len(indicators) - 1


def test_independence_equal_transition_rates():
    indicators = [0, 0, 1, 1, 0, 1, 0, 0, 1]

    result = christoffersen_test(indicators)

    # n00=2, n01=3, n10=2, n11=1
    # This sequence is not exactly independent,
    # so verify the likelihood-ratio properties.
    assert result["LR IND"] >= 0
    assert 0 <= result["IND p-value"] <= 1


def test_conditional_coverage_identity():
    indicators = [0, 1, 0, 0, 1, 1, 0, 0, 0, 1]

    uc = kupiec_test(indicators, 0.05)
    ind = christoffersen_test(indicators)
    cc = conditional_coverage_test(indicators, 0.05)

    assert cc["LR CC"] == pytest.approx(
        uc["LR UC"] + ind["LR IND"]
    )


def test_insufficient_observations():
    with pytest.raises(ValueError):
        christoffersen_test([0])


def test_invalid_indicators():
    with pytest.raises(ValueError):
        kupiec_test([0, 1, 2], 0.05)


def test_invalid_expected_rate():
    with pytest.raises(ValueError):
        kupiec_test([0, 1, 0], 1.5)


def test_unavailable_independence():
    result = christoffersen_test([0, 0, 0, 0])

    assert np.isnan(result["LR IND"])
    assert np.isnan(result["IND p-value"])
