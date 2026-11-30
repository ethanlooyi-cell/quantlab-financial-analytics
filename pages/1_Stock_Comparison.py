
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px

st.title("Multi-Stock Comparison")
st.write("Compare historical returns, volatility and correlations.")

# Step 1: Select assets
tickers = st.multiselect(
    "Select stocks",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT", "SPY"]
)

period = st.selectbox(
    "Historical period",
    ["1y", "2y", "5y"],
    index=1
)

# Step 2: Download historical prices
@st.cache_data(ttl=3600)
def get_prices(symbols, period):
    data = yf.download(
        list(symbols),
        period=period,
        auto_adjust=True,
        progress=False
    )

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = list(symbols)

    return prices

if len(tickers) < 2:
    st.warning("Please select at least two stocks.")
    st.stop()

prices = get_prices(tuple(tickers), period)
prices = prices.reindex(columns=tickers).dropna()

if prices.empty or len(prices) < 2:
    st.error("Insufficient historical price data.")
    st.stop()

# Step 3: Calculate daily returns
returns = prices.pct_change().dropna()

# Step 4: Normalise prices to 100
normalised = prices.div(prices.iloc[0]).mul(100)

st.subheader("Normalised Stock Performance")

fig = px.line(
    normalised,
    title="Growth of 100 Units Invested"
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Normalised Value",
    legend_title="Stock"
)

st.plotly_chart(fig, width="stretch")

# Step 5: Calculate risk metrics
annual_returns = returns.mean() * 252
volatility = returns.std() * np.sqrt(252)
cumulative_returns = prices.iloc[-1] / prices.iloc[0] - 1

summary = pd.DataFrame({
    "Cumulative Return": cumulative_returns,
    "Annualised Mean Return": annual_returns,
    "Annualised Volatility": volatility
})

st.subheader("Risk and Return Summary")

st.dataframe(
    summary.style.format("{:.2%}"),
    width="stretch"
)

# Step 6: Correlation matrix
correlation = returns.corr()

st.subheader("Return Correlation Heatmap")

fig_corr = px.imshow(
    correlation,
    text_auto=".2f",
    zmin=-1,
    zmax=1,
    color_continuous_scale="RdBu_r",
    title="Daily Return Correlations"
)

st.plotly_chart(fig_corr, width="stretch")


# Step 7: Risk-return scatter plot

st.subheader("Risk vs Return")

risk_return = pd.DataFrame({
    "Ticker": tickers,
    "Annualised Return": annual_returns.reindex(tickers).values * 100,
    "Annualised Volatility": volatility.reindex(tickers).values * 100
})

# Calculate Sharpe ratio
risk_free_rate = 0.03  # Illustrative annual rate

risk_return["Sharpe Ratio"] = (
    (risk_return["Annualised Return"] / 100 - risk_free_rate)
    / (risk_return["Annualised Volatility"] / 100)
)

# Create scatter plot
fig_risk = px.scatter(
    risk_return,
    x="Annualised Volatility",
    y="Annualised Return",
    color="Sharpe Ratio",
    text="Ticker",
    hover_name="Ticker",
    color_continuous_scale="Viridis",
    title="Annualised Risk-Return Comparison"
)

fig_risk.update_traces(
    marker=dict(size=14),
    textposition="top center"
)

fig_risk.update_layout(
    xaxis_title="Annualised Volatility (%)",
    yaxis_title="Annualised Arithmetic Mean Return (%)"
)

st.plotly_chart(fig_risk, width="stretch")
