
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.optimize import minimize

st.title("Portfolio Backtesting")
st.write("Evaluate portfolio strategies on unseen historical data.")

tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
    ["2y", "5y", "10y"],
    index=1
)

train_fraction = st.slider(
    "Training data (%)",
    min_value=50,
    max_value=85,
    value=70,
    step=5
) / 100

risk_free_rate = st.number_input(
    "Annual risk-free rate (%)",
    value=3.0,
    min_value=0.0,
    max_value=20.0
) / 100

if len(tickers) < 2:
    st.warning("Select at least two stocks.")
    st.stop()

@st.cache_data(ttl=3600)
def load_prices(symbols, period):
    data = yf.download(
        list(symbols) + ["SPY"],
        period=period,
        auto_adjust=True,
        progress=False
    )
    return data["Close"]

prices = load_prices(tuple(tickers), period)
prices = prices.reindex(columns=tickers + ["SPY"]).dropna()

if len(prices) < 100:
    st.error("Insufficient data for backtesting.")
    st.stop()

returns = prices.pct_change().dropna()

split = int(len(returns) * train_fraction)

train = returns.iloc[:split][tickers]
test = returns.iloc[split:]

mu = train.mean().to_numpy() * 252
cov = train.cov().to_numpy() * 252

n = len(tickers)
equal_weights = np.ones(n) / n

constraints = [{
    "type": "eq",
    "fun": lambda w: np.sum(w) - 1
}]

bounds = [(0, 1)] * n

def variance(w):
    return float(w @ cov @ w)

def negative_sharpe(w):
    vol = np.sqrt(max(variance(w), 0))
    if vol < 1e-12:
        return 1e6
    return -(w @ mu - risk_free_rate) / vol

min_var = minimize(
    variance,
    equal_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

max_sharpe = minimize(
    negative_sharpe,
    equal_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not min_var.success or not max_sharpe.success:
    st.error("Portfolio optimisation failed.")
    st.stop()

strategies = {
    "Equal Weight": equal_weights,
    "Minimum Variance": min_var.x,
    "Maximum Sharpe": max_sharpe.x
}

# Fixed-weight daily-rebalanced portfolios
test_returns = pd.DataFrame(index=test.index)

for name, weights in strategies.items():
    test_returns[name] = test[tickers].to_numpy() @ weights

test_returns["SPY Benchmark"] = test["SPY"]

# Growth of an initial $100
growth = 100 * (1 + test_returns).cumprod()

st.subheader("Out-of-Sample Portfolio Performance")

fig = px.line(
    growth,
    title="Growth of $100 During the Test Period"
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)"
)

st.plotly_chart(fig, width="stretch")

# Performance statistics
summary = pd.DataFrame(index=test_returns.columns)

summary["Cumulative Return"] = (
    growth.iloc[-1] / 100 - 1
)

summary["Annualised Volatility"] = (
    test_returns.std() * np.sqrt(252)
)

summary["Sharpe Ratio"] = (
    (test_returns.mean() * 252 - risk_free_rate)
    / summary["Annualised Volatility"]
)

summary["Maximum Drawdown"] = (
    growth.div(growth.cummax().clip(lower=100))
    .sub(1)
    .min()
)

st.subheader("Backtesting Results")

st.dataframe(
    summary.style.format({
        "Cumulative Return": "{:.2%}",
        "Annualised Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.3f}",
        "Maximum Drawdown": "{:.2%}"
    }),
    width="stretch"
)

st.subheader("Training-Period Portfolio Weights")

weights_table = pd.DataFrame(
    strategies,
    index=tickers
)

st.dataframe(
    weights_table.style.format("{:.2%}"),
    width="stretch"
)

st.caption(
    "Portfolio weights are estimated using training data only. "
    "The test period is strictly later than the training period. "
    "Portfolio strategies assume daily rebalancing to fixed weights "
    "with zero transaction costs. "
    "Results are historical and not investment forecasts."
)
