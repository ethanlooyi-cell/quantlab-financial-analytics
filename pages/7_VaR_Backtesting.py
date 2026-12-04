
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from scipy.stats import norm, binomtest, chi2

st.title("VaR Backtesting & Statistical Validation")

st.write(
    "Evaluate the calibration of historical and "
    "normal-distribution Value at Risk models."
)

# 1. User inputs
tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
    ["2y", "5y", "10y"],
    index=1
)

confidence = st.slider(
    "VaR confidence level (%)",
    min_value=90,
    max_value=99,
    value=95
) / 100

window = st.slider(
    "Rolling estimation window (trading days)",
    min_value=126,
    max_value=504,
    value=252,
    step=21
)

significance = st.selectbox(
    "Statistical significance level",
    [0.01, 0.05, 0.10],
    index=1
)

if len(tickers) < 1:
    st.warning("Select at least one asset.")
    st.stop()

# 2. Download data
@st.cache_data(ttl=3600)
def load_prices(symbols, period):
    data = yf.download(
        list(symbols),
        period=period,
        auto_adjust=True,
        progress=False
    )

    close = data["Close"]

    if isinstance(close, pd.Series):
        close = close.to_frame(name=symbols[0])

    return close

prices = load_prices(tuple(tickers), period)
prices = prices.reindex(columns=tickers).dropna()

asset_returns = prices.pct_change().dropna()

if len(asset_returns) <= window:
    st.error("Insufficient observations for rolling backtesting.")
    st.stop()

# 3. Equal-weighted portfolio
weights = np.ones(len(tickers)) / len(tickers)

portfolio_returns = pd.Series(
    asset_returns.to_numpy() @ weights,
    index=asset_returns.index
)

losses = -portfolio_returns

# 4. Rolling one-day-ahead VaR forecasts
records = []

for t in range(window, len(losses)):

    # Historical observations available before day t
    training_losses = losses.iloc[t-window:t]

    # Historical VaR
    historical_var = np.quantile(
        training_losses,
        confidence
    )

    # Parametric normal VaR
    mu = training_losses.mean()
    sigma = training_losses.std(ddof=1)

    normal_var = mu + norm.ppf(confidence) * sigma

    # Realised loss on day t
    actual_loss = losses.iloc[t]

    records.append({
        "Date": losses.index[t],
        "Actual Loss": actual_loss,
        "Historical VaR": historical_var,
        "Normal VaR": normal_var,
        "Historical Exceedance": int(
            actual_loss > historical_var
        ),
        "Normal Exceedance": int(
            actual_loss > normal_var
        )
    })

results = pd.DataFrame(records).set_index("Date")


# Advanced VaR statistical backtesting

def xlogy_safe(count, probability):
    """
    Compute count * log(probability), treating
    0 * log(0) as 0.
    """
    if count == 0:
        return 0.0

    if probability <= 0:
        return -np.inf

    return count * np.log(probability)


def binomial_loglik(successes, trials, probability):
    """Bernoulli log-likelihood, excluding constants."""
    failures = trials - successes

    return (
        xlogy_safe(successes, probability)
        + xlogy_safe(failures, 1 - probability)
    )


def kupiec_test(indicators, expected_rate):
    """
    Kupiec unconditional coverage likelihood-ratio test.
    """
    indicators = np.asarray(indicators, dtype=int)

    n = len(indicators)
    x = int(indicators.sum())

    observed_rate = x / n

    ll_null = binomial_loglik(
        x, n, expected_rate
    )

    ll_alt = binomial_loglik(
        x, n, observed_rate
    )

    lr_uc = max(0.0, 2 * (ll_alt - ll_null))
    p_value = chi2.sf(lr_uc, df=1)

    return {
        "LR UC": lr_uc,
        "UC p-value": p_value
    }

def christoffersen_test(indicators):
    """
    Christoffersen first-order independence test.
    """
    indicators = np.asarray(indicators, dtype=int)

    previous = indicators[:-1]
    current = indicators[1:]

    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    row0 = n00 + n01
    row1 = n10 + n11

    total = row0 + row1

    # Transition probabilities
    pi01 = n01 / row0 if row0 > 0 else np.nan
    pi11 = n11 / row1 if row1 > 0 else np.nan

    # Overall transition exceedance probability
    pi = (n01 + n11) / total

    # If one previous state was never observed,
    # the two transition probabilities cannot
    # be meaningfully compared.
    if row0 == 0 or row1 == 0:
        return {
            "LR IND": np.nan,
            "IND p-value": np.nan,
            "n00": n00,
            "n01": n01,
            "n10": n10,
            "n11": n11,
            "P(Breach | No Breach)": pi01,
            "P(Breach | Breach)": pi11
        }

    ll_independent = binomial_loglik(
        n01 + n11, total, pi
    )

    ll_markov = (
        binomial_loglik(n01, row0, pi01)
        + binomial_loglik(n11, row1, pi11)
    )

    lr_ind = max(
        0.0,
        2 * (ll_markov - ll_independent)
    )

    p_value = chi2.sf(lr_ind, df=1)

    return {
        "LR IND": lr_ind,
        "IND p-value": p_value,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "P(Breach | No Breach)": pi01,
        "P(Breach | Breach)": pi11
    }

# 5. Coverage tests
expected_rate = 1 - confidence

def coverage_test(exceedances):
    x = int(exceedances.sum())
    n = len(exceedances)

    test = binomtest(
        x,
        n,
        p=expected_rate,
        alternative="two-sided"
    )

    return {
        "Exceedances": x,
        "Expected Exceedances": n * expected_rate,
        "Observed Rate": x / n,
        "P-value": test.pvalue,
        "Decision": (
            "Reject H0"
            if test.pvalue < significance
            else "Do not reject H0"
        )
    }

historical_test = coverage_test(
    results["Historical Exceedance"]
)

normal_test = coverage_test(
    results["Normal Exceedance"]
)

# Calculate advanced coverage tests

advanced_results = []
transition_results = []

models = {
    "Historical VaR": results["Historical Exceedance"],
    "Normal VaR": results["Normal Exceedance"]
}

for model_name, indicators in models.items():

    uc = kupiec_test(
        indicators,
        expected_rate
    )

    ind = christoffersen_test(indicators)

    # Combined conditional coverage statistic
    if np.isfinite(ind["LR IND"]):
        lr_cc = uc["LR UC"] + ind["LR IND"]
        cc_p_value = chi2.sf(lr_cc, df=2)
    else:
        lr_cc = np.nan
        cc_p_value = np.nan

    advanced_results.append({
        "Model": model_name,
        "LR UC": uc["LR UC"],
        "UC p-value": uc["UC p-value"],
        "LR IND": ind["LR IND"],
        "IND p-value": ind["IND p-value"],
        "LR CC": lr_cc,
        "CC p-value": cc_p_value
    })

    transition_results.append({
        "Model": model_name,
        "n00": ind["n00"],
        "n01": ind["n01"],
        "n10": ind["n10"],
        "n11": ind["n11"],
        "P(Breach | No Breach)": ind[
            "P(Breach | No Breach)"
        ],
        "P(Breach | Breach)": ind[
            "P(Breach | Breach)"
        ]
    })

advanced_df = pd.DataFrame(advanced_results)
transition_df = pd.DataFrame(transition_results)

# 6. Summary table
st.subheader("VaR Coverage Test Results")

summary = pd.DataFrame({
    "Historical VaR": historical_test,
    "Normal VaR": normal_test
}).T

st.dataframe(
    summary,
    width="stretch"
)

st.caption(
    "H0: The unconditional exceedance probability equals "
    f"{expected_rate:.1%}. "
    "The exact binomial test assumes independent exceedances. "
    "Failure to reject H0 does not prove the model is correct."
)

# 7. Visualise realised losses and forecasts
st.subheader("One-Day-Ahead VaR Forecasts")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Actual Loss"] * 100,
        mode="lines",
        name="Actual Daily Loss",
        line=dict(
            color="#64748B",
            width=1.5
        )
    )
)

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Historical VaR"] * 100,
        mode="lines",
        name="Historical VaR",
        line=dict(
            color="#DC2626",
            width=2
        )
    )
)

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Normal VaR"] * 100,
        mode="lines",
        name="Normal VaR",
        line=dict(
            color="#2563EB",
            width=2,
            dash="dash"
        )
    )
)

# Mark historical VaR exceedances
exceedances = results[
    results["Historical Exceedance"] == 1
]

fig.add_trace(
    go.Scatter(
        x=exceedances.index,
        y=exceedances["Actual Loss"] * 100,
        mode="markers",
        name="Historical VaR Exceedance",
        marker=dict(
            color="#F97316",
            size=8,
            symbol="x"
        )
    )
)

fig.update_layout(
    template="plotly_white",
    height=600,
    title="Rolling VaR Forecasts vs Realised Losses",
    xaxis_title="Date",
    yaxis_title="Daily Loss (%)",
    hovermode="x unified"
)

st.plotly_chart(fig, width="stretch")

# 8. Model comparison
st.subheader("Model Calibration Comparison")

comparison = pd.DataFrame({
    "Model": ["Historical VaR", "Normal VaR"],
    "Observed Exceedance Rate": [
        historical_test["Observed Rate"],
        normal_test["Observed Rate"]
    ],
    "Expected Exceedance Rate": [
        expected_rate,
        expected_rate
    ]
})

fig_comparison = go.Figure()

fig_comparison.add_trace(
    go.Bar(
        x=comparison["Model"],
        y=comparison["Observed Exceedance Rate"] * 100,
        marker_color=["#DC2626", "#2563EB"],
        name="Observed"
    )
)

fig_comparison.add_hline(
    y=expected_rate * 100,
    line_dash="dash",
    line_color="#64748B",
    annotation_text="Expected Exceedance Rate"
)

fig_comparison.update_layout(
    template="plotly_white",
    height=450,
    title="Observed vs Expected VaR Exceedance Rates",
    yaxis_title="Exceedance Rate (%)",
    xaxis_title="VaR Model"
)

st.plotly_chart(fig_comparison, width="stretch")


# 9. Advanced VaR backtesting results

st.subheader("Advanced VaR Statistical Tests")

st.write(
    "Likelihood-ratio tests of unconditional coverage, "
    "first-order independence and conditional coverage."
)

st.dataframe(
    advanced_df.style.format({
        "LR UC": "{:.3f}",
        "UC p-value": "{:.4f}",
        "LR IND": "{:.3f}",
        "IND p-value": "{:.4f}",
        "LR CC": "{:.3f}",
        "CC p-value": "{:.4f}"
    }),
    hide_index=True,
    width="stretch"
)

st.subheader("Exceedance Transition Analysis")

st.dataframe(
    transition_df.style.format({
        "P(Breach | No Breach)": "{:.2%}",
        "P(Breach | Breach)": "{:.2%}"
    }),
    hide_index=True,
    width="stretch"
)

# Display decisions
st.subheader("Hypothesis Test Decisions")

for _, row in advanced_df.iterrows():

    st.markdown(f"**{row['Model']}**")

    c1, c2, c3 = st.columns(3)

    def decision(p):
        if pd.isna(p):
            return "Unavailable"
        return (
            "Reject H0"
            if p < significance
            else "Do not reject H0"
        )

    c1.metric(
        "Unconditional Coverage",
        decision(row["UC p-value"])
    )

    c2.metric(
        "Independence",
        decision(row["IND p-value"])
    )

    c3.metric(
        "Conditional Coverage",
        decision(row["CC p-value"])
    )

st.caption(
    "Likelihood-ratio p-values use asymptotic chi-square "
    "approximations. Results may be unreliable with very "
    "few exceedances or short backtesting samples."
)

# 10. Exceedance clustering heatmap

st.subheader("VaR Exceedance Clustering")

selected_model = st.selectbox(
    "Select VaR model",
    ["Historical VaR", "Normal VaR"],
    key="clustering_model"
)

indicator_column = (
    "Historical Exceedance"
    if selected_model == "Historical VaR"
    else "Normal Exceedance"
)

clustering = pd.DataFrame({
    "Date": results.index,
    "Exceedance": results[indicator_column].values
})

clustering["Year"] = clustering["Date"].dt.year
clustering["Month"] = clustering["Date"].dt.month

monthly = (
    clustering
    .groupby(["Year", "Month"])["Exceedance"]
    .sum()
    .reset_index()
)

heatmap_data = monthly.pivot(
    index="Year",
    columns="Month",
    values="Exceedance"
)

heatmap_data = heatmap_data.reindex(
    columns=range(1, 13)
)

import plotly.express as px

fig_heatmap = px.imshow(
    heatmap_data,
    labels={
        "x": "Month",
        "y": "Year",
        "color": "VaR Breaches"
    },
    color_continuous_scale="YlOrRd",
    aspect="auto",
    title=f"{selected_model} — Monthly VaR Exceedances"
)

fig_heatmap.update_xaxes(
    tickmode="array",
    tickvals=list(range(1, 13)),
    ticktext=[
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]
)

fig_heatmap.update_layout(
    height=420,
    template="plotly_white"
)

st.plotly_chart(fig_heatmap, width="stretch")
