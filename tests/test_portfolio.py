
import numpy as np
import pytest

from src.portfolio_math import (
    portfolio_variance,
    portfolio_volatility,
    validate_weights,
    rebalance_holdings
)


def test_portfolio_variance():
    weights = np.array([0.5, 0.5])

    covariance = np.array([
        [0.04, 0.01],
        [0.01, 0.09]
    ])

    result = portfolio_variance(weights, covariance)

    assert result == pytest.approx(0.0375)


def test_portfolio_volatility():
    weights = np.array([0.5, 0.5])

    covariance = np.array([
        [0.04, 0.01],
        [0.01, 0.09]
    ])

    result = portfolio_volatility(weights, covariance)

    assert result == pytest.approx(np.sqrt(0.0375))


def test_valid_weights():
    assert validate_weights(
        [0.5, 0.3, 0.2],
        max_weight=0.5
    )


def test_invalid_weights():
    assert not validate_weights([0.7, 0.4])
    assert not validate_weights([-0.1, 1.1])
    assert not validate_weights(
        [0.7, 0.3],
        max_weight=0.5
    )


def test_rebalancing_preserves_accounting():
    holdings = np.array([60.0, 40.0])
    target = np.array([0.5, 0.5])

    new_holdings, traded, cost = rebalance_holdings(
        holdings,
        target,
        cost_rate=0.001
    )

    before = holdings.sum()
    after = new_holdings.sum()

    assert before == pytest.approx(after + cost)
    assert traded == pytest.approx(
        np.abs(new_holdings - holdings).sum()
    )
    assert new_holdings / after == pytest.approx(target)


def test_zero_cost_rebalancing():
    holdings = np.array([70.0, 30.0])
    target = np.array([0.5, 0.5])

    new_holdings, traded, cost = rebalance_holdings(
        holdings,
        target,
        cost_rate=0.0
    )

    assert new_holdings.sum() == pytest.approx(100.0)
    assert traded == pytest.approx(40.0)
    assert cost == pytest.approx(0.0)


def test_invalid_transaction_cost():
    with pytest.raises(ValueError):
        rebalance_holdings(
            [60, 40],
            [0.5, 0.5],
            cost_rate=-0.01
        )
