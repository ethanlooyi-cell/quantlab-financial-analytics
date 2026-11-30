
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px

st.title("Portfolio Optimisation")
st.write("Explore portfolio allocation, risk and expected returns.")

# 1. Select stocks
tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
    ["1y", "2y", "5y"],
    index=1
)

risk_free_rate = st.number_input(
    "Annual risk-free rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=3.0,
    step=0.25
) / 100

if len(tickers) < 2:
    st.warning("Select at least two assets.")
    st.stop()

# 2. Download data
@st.cache_data(ttl=3600)
def get_prices(symbols, period):
    data = yf.download(
        list(symbols),
        period=period,
        auto_adjust=True,
        progress=False
    )
    return data["Close"]

prices = get_prices(tuple(tickers), period)
prices = prices.reindex(columns=tickers).dropna()

if len(prices) < 3:
    st.error("Insufficient historical data.")
    st.stop()

returns = prices.pct_change().dropna()

# 3. Estimate annualised parameters
mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252

# 4. Portfolio allocation
st.subheader("Portfolio Allocation")

st.write(
    "Adjust the weights below. "
    "Weights are automatically normalised to sum to 100%."
)

raw_weights = []

for ticker in tickers:
    weight = st.slider(
        f"{ticker} allocation",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key=f"weight_{ticker}"
    )
    raw_weights.append(weight)

raw_weights = np.array(raw_weights, dtype=float)

if raw_weights.sum() == 0:
    st.warning("At least one weight must be positive.")
    st.stop()

weights = raw_weights / raw_weights.sum()

allocation = pd.DataFrame({
    "Ticker": tickers,
    "Weight": weights
})

fig_alloc = px.pie(
    allocation,
    names="Ticker",
    values="Weight",
    hole=0.5,
    title="Portfolio Allocation"
)

st.plotly_chart(fig_alloc, width="stretch")

st.dataframe(
    allocation.style.format({"Weight": "{:.2%}"}),
    hide_index=True
)

# 5. Portfolio performance
portfolio_return = float(
    weights @ mean_returns.to_numpy()
)

portfolio_variance = float(
    weights @ cov_matrix.to_numpy() @ weights
)

portfolio_volatility = np.sqrt(
    max(portfolio_variance, 0)
)

sharpe_ratio = (
    (portfolio_return - risk_free_rate)
    / portfolio_volatility
    if portfolio_volatility > 0
    else np.nan
)

st.subheader("Portfolio Risk and Return")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Estimated Annual Return",
    f"{portfolio_return:.2%}"
)

col2.metric(
    "Annualised Volatility",
    f"{portfolio_volatility:.2%}"
)

col3.metric(
    "Sharpe Ratio",
    f"{sharpe_ratio:.2f}"
)

# 6. Simulate random portfolios
st.subheader("Portfolio Opportunity Set")

n_portfolios = 5000
rng = np.random.default_rng(42)

random_weights = rng.dirichlet(
    np.ones(len(tickers)),
    size=n_portfolios
)

mu = mean_returns.to_numpy()
cov = cov_matrix.to_numpy()

sim_returns = random_weights @ mu

sim_variances = np.einsum(
    "ij,jk,ik->i",
    random_weights,
    cov,
    random_weights
)

sim_volatility = np.sqrt(
    np.maximum(sim_variances, 0)
)

sim_sharpe = np.divide(
    sim_returns - risk_free_rate,
    sim_volatility,
    out=np.full(n_portfolios, np.nan),
    where=sim_volatility > 0
)

simulation = pd.DataFrame({
    "Volatility": sim_volatility * 100,
    "Return": sim_returns * 100,
    "Sharpe Ratio": sim_sharpe
})

fig = px.scatter(
    simulation,
    x="Volatility",
    y="Return",
    color="Sharpe Ratio",
    color_continuous_scale="Viridis",
    opacity=0.65,
    title="Simulated Portfolio Risk-Return Combinations",
    labels={
        "Volatility": "Annualised Volatility (%)",
        "Return": "Estimated Annual Return (%)"
    }
)

# Highlight selected portfolio
fig.add_scatter(
    x=[portfolio_volatility * 100],
    y=[portfolio_return * 100],
    mode="markers",
    marker=dict(
        size=17,
        color="red",
        symbol="star",
        line=dict(color="white", width=1)
    ),
    name="Your Portfolio"
)

fig.update_layout(
    height=600,
    template="plotly_white"
)

st.plotly_chart(fig, width="stretch")

st.caption(
    "Returns and covariance are estimated from historical data. "
    "The simulated portfolios are long-only and fully invested. "
    "Results are illustrative, not investment forecasts."
)
