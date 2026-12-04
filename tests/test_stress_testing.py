
import numpy as np
import pytest

from src.stress_testing import (
    simulate_bootstrap,
    stress_scenario
)


def test_bootstrap_shape():
    paths = simulate_bootstrap(
        historical_returns=[0.01, -0.02, 0.03],
        initial_value=1000,
        years=1,
        trading_days=10,
        n_simulations=50
    )

    assert paths.shape == (11, 50)


def test_bootstrap_initial_value():
    paths = simulate_bootstrap(
        historical_returns=[0.01, -0.01],
        initial_value=1000,
        trading_days=10,
        n_simulations=20
    )

    assert np.allclose(paths[0], 1000)


def test_bootstrap_reproducibility():
    kwargs = dict(
        historical_returns=[0.01, -0.02, 0.03],
        trading_days=20,
        n_simulations=100,
        seed=42
    )

    a = simulate_bootstrap(**kwargs)
    b = simulate_bootstrap(**kwargs)

    assert np.array_equal(a, b)


def test_bootstrap_uses_historical_returns():
    historical = np.array([0.01, -0.02, 0.03])

    paths = simulate_bootstrap(
        historical_returns=historical,
        trading_days=20,
        n_simulations=100
    )

    realised_returns = paths[1:] / paths[:-1] - 1

    assert np.all(
        np.isclose(
            realised_returns[..., None],
            historical
        ).any(axis=-1)
    )


def test_block_bootstrap_consecutive_returns():
    historical = np.array([
        0.01, 0.02, 0.03, 0.04, 0.05
    ])

    paths = simulate_bootstrap(
        historical_returns=historical,
        trading_days=12,
        n_simulations=30,
        block_size=3,
        seed=42
    )

    realised = paths[1:] / paths[:-1] - 1

    # Within each sampled block, observations must
    # advance consecutively through historical data.
    for start in range(0, 12, 3):
        block = realised[start:start + 3]

        for column in range(block.shape[1]):
            indices = [
                int(np.argmin(np.abs(historical - r)))
                for r in block[:, column]
            ]

            for i in range(len(indices) - 1):
                assert indices[i + 1] == (
                    indices[i] + 1
                ) % len(historical)


def test_stress_scenario_return():
    result = stress_scenario(
        weights=[0.5, 0.5],
        asset_shocks=[-0.20, -0.10],
        initial_value=10000
    )

    assert result["Portfolio Return"] == pytest.approx(-0.15)
    assert result["Ending Value"] == pytest.approx(8500)
    assert result["Profit/Loss"] == pytest.approx(-1500)


def test_stress_contributions():
    weights = np.array([0.2, 0.3, 0.5])
    shocks = np.array([-0.4, -0.2, -0.1])

    result = stress_scenario(weights, shocks)

    assert result["Portfolio Return"] == pytest.approx(
        np.sum(weights * shocks)
    )


def test_invalid_bootstrap_returns():
    with pytest.raises(ValueError):
        simulate_bootstrap(
            historical_returns=[0.01, -1.2]
        )


def test_invalid_stress_weights():
    with pytest.raises(ValueError):
        stress_scenario(
            weights=[0.7, 0.7],
            asset_shocks=[-0.1, -0.2]
        )


def test_invalid_block_size():
    with pytest.raises(ValueError):
        simulate_bootstrap(
            historical_returns=[0.01, 0.02],
            block_size=5
        )
