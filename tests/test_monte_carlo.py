
import numpy as np
import pytest

from src.monte_carlo import (
    simulate_gbm,
    terminal_statistics
)


def test_simulation_shape():
    paths = simulate_gbm(
        initial_value=10000,
        annual_drift=0.08,
        annual_volatility=0.20,
        years=1,
        n_simulations=100,
        seed=42
    )

    assert paths.shape == (253, 100)


def test_initial_wealth_preserved():
    paths = simulate_gbm(
        initial_value=10000,
        annual_drift=0.08,
        annual_volatility=0.20,
        n_simulations=100
    )

    assert np.all(paths[0] == 10000)


def test_simulation_reproducibility():
    parameters = {
        "initial_value": 10000,
        "annual_drift": 0.08,
        "annual_volatility": 0.20,
        "n_simulations": 100,
        "seed": 42
    }

    paths1 = simulate_gbm(**parameters)
    paths2 = simulate_gbm(**parameters)

    assert np.array_equal(paths1, paths2)


def test_zero_volatility():
    paths = simulate_gbm(
        initial_value=10000,
        annual_drift=0.10,
        annual_volatility=0,
        years=1,
        n_simulations=100
    )

    expected_terminal = 10000 * np.exp(0.10)

    assert np.allclose(
        paths[-1],
        expected_terminal
    )


def test_positive_simulated_wealth():
    paths = simulate_gbm(
        initial_value=10000,
        annual_drift=0.08,
        annual_volatility=0.30,
        n_simulations=1000
    )

    assert np.all(paths > 0)


def test_theoretical_expected_terminal_value():
    initial_value = 10000
    drift = 0.08
    years = 1

    paths = simulate_gbm(
        initial_value=initial_value,
        annual_drift=drift,
        annual_volatility=0.20,
        years=years,
        n_simulations=20000,
        seed=42
    )

    theoretical_mean = (
        initial_value * np.exp(drift * years)
    )

    simulated_mean = paths[-1].mean()

    # Monte Carlo sampling introduces random error.
    assert simulated_mean == pytest.approx(
        theoretical_mean,
        rel=0.02
    )


def test_terminal_statistics():
    paths = np.array([
        [100, 100, 100, 100],
        [80, 90, 110, 120]
    ])

    stats = terminal_statistics(
        paths,
        initial_value=100,
        confidence=0.75
    )

    assert stats["Mean Terminal Value"] == pytest.approx(100)
    assert stats["Median Terminal Value"] == pytest.approx(100)
    assert stats["Probability of Loss"] == pytest.approx(0.5)
    assert stats["VaR"] == pytest.approx(12.5)
    assert stats["Expected Shortfall"] == pytest.approx(20)


def test_invalid_initial_value():
    with pytest.raises(ValueError):
        simulate_gbm(
            initial_value=-100,
            annual_drift=0.08,
            annual_volatility=0.20
        )


def test_invalid_volatility():
    with pytest.raises(ValueError):
        simulate_gbm(
            initial_value=10000,
            annual_drift=0.08,
            annual_volatility=-0.20
        )


def test_invalid_confidence():
    paths = np.array([
        [100, 100],
        [90, 110]
    ])

    with pytest.raises(ValueError):
        terminal_statistics(
            paths,
            initial_value=100,
            confidence=1.5
        )
