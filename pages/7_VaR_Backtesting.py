
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from scipy.stats import norm, binomtest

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
