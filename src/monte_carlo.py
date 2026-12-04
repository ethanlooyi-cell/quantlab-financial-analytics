
import numpy as np


def simulate_gbm(
    initial_value,
    annual_drift,
    annual_volatility,
    years=1,
    n_simulations=5000,
    trading_days=252,
    seed=42
):
    """
    Simulate portfolio wealth using Geometric Brownian Motion.

    Returns:
        paths: NumPy array of shape
               (n_steps + 1, n_simulations)
    """

    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial portfolio value must be positive.")

    if not np.isfinite(annual_drift):
        raise ValueError("Annual drift must be finite.")

    if (
        not np.isfinite(annual_volatility)
        or annual_volatility < 0
    ):
        raise ValueError("Volatility must be non-negative.")

    if (
        not isinstance(years, (int, np.integer))
        or years <= 0
    ):
        raise ValueError("Years must be a positive integer.")

    if (
        not isinstance(n_simulations, (int, np.integer))
        or n_simulations <= 0
    ):
        raise ValueError("Number of simulations must be positive.")

    if (
        not isinstance(trading_days, (int, np.integer))
        or trading_days <= 0
    ):
        raise ValueError("Trading days must be positive.")

    n_steps = years * trading_days
    dt = 1 / trading_days

    rng = np.random.default_rng(seed)

    shocks = rng.standard_normal(
        size=(n_steps, n_simulations)
    )

    log_increments = (
        (annual_drift - 0.5 * annual_volatility**2) * dt
        + annual_volatility * np.sqrt(dt) * shocks
    )

    log_paths = np.vstack([
        np.zeros(n_simulations),
        np.cumsum(log_increments, axis=0)
    ])

    paths = initial_value * np.exp(log_paths)

    return paths


def terminal_statistics(paths, initial_value, confidence=0.95):
    """
    Calculate terminal wealth and downside risk statistics.

    VaR and ES are signed monetary loss measures.
    """

    paths = np.asarray(paths, dtype=float)

    if (
        paths.ndim != 2
        or paths.shape[0] < 2
        or paths.shape[1] < 1
        or not np.all(np.isfinite(paths))
        or not np.isfinite(initial_value)
        or initial_value <= 0
        or not 0 < confidence < 1
    ):
        raise ValueError("Invalid simulation paths or parameters.")

    terminal_values = paths[-1]
    losses = initial_value - terminal_values

    var = float(np.quantile(losses, confidence))
    es = float(np.mean(losses[losses >= var]))

    return {
        "Mean Terminal Value": float(np.mean(terminal_values)),
        "Median Terminal Value": float(np.median(terminal_values)),
        "Probability of Loss": float(
            np.mean(terminal_values < initial_value)
        ),
        "5th Percentile": float(
            np.quantile(terminal_values, 0.05)
        ),
        "95th Percentile": float(
            np.quantile(terminal_values, 0.95)
        ),
        "VaR": var,
        "Expected Shortfall": es
    }
