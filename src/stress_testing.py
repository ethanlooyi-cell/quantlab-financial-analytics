
import numpy as np


def simulate_bootstrap(
    historical_returns,
    initial_value=10000,
    years=1,
    n_simulations=5000,
    trading_days=252,
    block_size=1,
    seed=42
):
    """
    Simulate portfolio wealth by resampling historical returns.

    block_size=1: ordinary historical bootstrap.
    block_size>1: circular moving-block bootstrap.

    Returns array with shape:
    (n_steps + 1, n_simulations).
    """

    r = np.asarray(historical_returns, dtype=float)

    if r.ndim != 1 or len(r) < 2:
        raise ValueError("At least two historical returns required.")

    if not np.all(np.isfinite(r)) or np.any(r <= -1):
        raise ValueError("Returns must be finite and greater than -100%.")

    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial value must be positive.")

    for value in [years, n_simulations, trading_days, block_size]:
        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value <= 0
        ):
            raise ValueError("Simulation parameters must be positive integers.")

    if block_size > len(r):
        raise ValueError("Block size cannot exceed historical sample length.")

    n_steps = years * trading_days
    rng = np.random.default_rng(seed)

    if block_size == 1:
        indices = rng.integers(
            0, len(r),
            size=(n_steps, n_simulations)
        )

    else:
        n_blocks = int(np.ceil(n_steps / block_size))

        starts = rng.integers(
            0, len(r),
            size=(n_blocks, n_simulations)
        )

        offsets = np.arange(block_size)

        indices = (
            starts[:, None, :]
            + offsets[None, :, None]
        ) % len(r)

        indices = indices.reshape(
            n_blocks * block_size,
            n_simulations
        )[:n_steps]


    sampled_returns = r[indices]

    # Logarithms improve numerical stability
    log_growth = np.vstack([
        np.zeros(n_simulations),
        np.cumsum(np.log1p(sampled_returns), axis=0)
    ])

    return initial_value * np.exp(log_growth)


def stress_scenario(
    weights,
    asset_shocks,
    initial_value=10000
):
    """
    Apply one-period percentage shocks to portfolio assets.

    Example:
        shocks = [-0.30, -0.20, -0.15]
    """

    w = np.asarray(weights, dtype=float)
    shocks = np.asarray(asset_shocks, dtype=float)

    if (
        w.ndim != 1
        or w.shape != shocks.shape
        or w.size == 0
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(shocks))
        or np.any(shocks < -1)
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1.0)
        or not np.isfinite(initial_value)
        or initial_value <= 0
    ):
        raise ValueError("Invalid portfolio weights, shocks or value.")

    portfolio_return = float(w @ shocks)

    return {
        "Portfolio Return": portfolio_return,
        "Ending Value": initial_value * (1 + portfolio_return),
        "Profit/Loss": initial_value * portfolio_return
    }
