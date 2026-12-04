
import numpy as np


def portfolio_variance(weights, covariance):
    """Calculate portfolio variance."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(covariance, dtype=float)

    return float(w @ cov @ w)


def portfolio_volatility(weights, covariance):
    """Calculate portfolio standard deviation."""
    variance = portfolio_variance(weights, covariance)
    return np.sqrt(max(variance, 0))


def validate_weights(weights, max_weight=1.0, tol=1e-6):
    """Check long-only, fully invested portfolio constraints."""
    w = np.asarray(weights, dtype=float)

    return bool(
        w.ndim == 1
        and w.size > 0
        and np.all(np.isfinite(w))
        and np.isfinite(max_weight)
        and 0 < max_weight <= 1
        and np.isclose(w.sum(), 1.0, atol=tol, rtol=0)
        and np.all(w >= -tol)
        and np.all(w <= max_weight + tol)
    )


def rebalance_holdings(holdings, target, cost_rate):
    """
    Rebalance using exact self-financing accounting.

    V_after = V_before - cost_rate * traded_notional
    """
    h = np.asarray(holdings, dtype=float)
    w = np.asarray(target, dtype=float)

    if (
        h.ndim != 1
        or h.shape != w.shape
        or not np.all(np.isfinite(h))
        or np.any(h < 0)
        or not validate_weights(w)
        or not np.isfinite(cost_rate)
        or not 0 <= cost_rate < 1
    ):
        raise ValueError("Invalid holdings, weights or cost rate.")

    before = float(h.sum())

    if before <= 0:
        raise ValueError("Portfolio value must be positive.")

    low, high = 0.0, before

    for _ in range(80):
        mid = (low + high) / 2
        traded = np.abs(mid * w - h).sum()

        if mid + cost_rate * traded > before:
            high = mid
        else:
            low = mid

    after = (low + high) / 2
    new_holdings = after * w

    traded_value = float(np.abs(new_holdings - h).sum())
    cost = traded_value * cost_rate

    return new_holdings, traded_value, cost
