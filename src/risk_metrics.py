
import numpy as np
from scipy.stats import chi2


def _validate_indicators(indicators, min_size=1):
    """Validate a binary VaR exceedance sequence."""
    values = np.asarray(indicators)

    if values.ndim != 1 or values.size < min_size:
        raise ValueError("Insufficient one-dimensional observations.")

    if not np.all(np.isin(values, [0, 1])):
        raise ValueError("Indicators must contain only 0 and 1.")

    return values.astype(int)


def xlogy_safe(count, probability):
    """Evaluate count * log(probability), including boundaries."""
    if count == 0:
        return 0.0

    if probability <= 0:
        return -np.inf

    return float(count * np.log(probability))


def binomial_loglik(successes, trials, probability):
    """Bernoulli log-likelihood without combinatorial constants."""
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    failures = trials - successes

    return (
        xlogy_safe(successes, probability)
        + xlogy_safe(failures, 1 - probability)
    )


def kupiec_test(indicators, expected_rate):
    """Kupiec unconditional coverage likelihood-ratio test."""
    indicators = _validate_indicators(indicators)

    if not 0 < expected_rate < 1:
        raise ValueError("Expected rate must be between 0 and 1.")

    n = len(indicators)
    x = int(indicators.sum())
    observed_rate = x / n

    ll_null = binomial_loglik(x, n, expected_rate)
    ll_alt = binomial_loglik(x, n, observed_rate)

    lr_uc = max(0.0, 2 * (ll_alt - ll_null))

    return {
        "LR UC": lr_uc,
        "UC p-value": chi2.sf(lr_uc, df=1)
    }


def christoffersen_test(indicators):
    """Christoffersen first-order independence test."""
    indicators = _validate_indicators(indicators, min_size=2)

    previous = indicators[:-1]
    current = indicators[1:]

    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    row0 = n00 + n01
    row1 = n10 + n11
    total = row0 + row1

    pi01 = n01 / row0 if row0 else np.nan
    pi11 = n11 / row1 if row1 else np.nan

    result = {
        "LR IND": np.nan,
        "IND p-value": np.nan,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "P(Breach | No Breach)": pi01,
        "P(Breach | Breach)": pi11
    }

    if row0 == 0 or row1 == 0:
        return result

    pi = (n01 + n11) / total

    ll_null = binomial_loglik(n01 + n11, total, pi)

    ll_alt = (
        binomial_loglik(n01, row0, pi01)
        + binomial_loglik(n11, row1, pi11)
    )

    lr_ind = max(0.0, 2 * (ll_alt - ll_null))

    result["LR IND"] = lr_ind
    result["IND p-value"] = chi2.sf(lr_ind, df=1)

    return result


def conditional_coverage_test(indicators, expected_rate):
    """Joint unconditional and first-order independence test."""
    uc = kupiec_test(indicators, expected_rate)
    ind = christoffersen_test(indicators)

    if not np.isfinite(ind["LR IND"]):
        return {
            "LR CC": np.nan,
            "CC p-value": np.nan
        }

    lr_cc = uc["LR UC"] + ind["LR IND"]

    return {
        "LR CC": lr_cc,
        "CC p-value": chi2.sf(lr_cc, df=2)
    }
