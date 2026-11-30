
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
    color_continuous_scale=[
    [0.00, "#C83B45"],  # Red - lowest Sharpe
    [0.25, "#DE684B"],
    [0.50, "#E6CC67"],  # Amber - middle
    [0.75, "#65B99A"],
    [1.00, "#168B77"]   # Green - highest Sharpe
],
    title="Annualised Risk-Return Comparison"
)


fig_risk.update_traces(
    marker=dict(
        size=18,
        line=dict(
            width=1.5,
            color="white"
        )
    ),
    textposition="top center",
    textfont=dict(size=13)
)

fig_risk.update_layout(
    template="plotly_white",
    height=550,

    title=dict(
        text="Risk vs Return: Stock Comparison",
        font=dict(size=20)
    ),

    xaxis=dict(
        title="Annualised Volatility (%)",
        showgrid=True,
        gridcolor="#E8EDF2",
        zeroline=False
    ),

    yaxis=dict(
        title="Annualised Arithmetic Mean Return (%)",
        showgrid=True,
        gridcolor="#E8EDF2",
        zeroline=False
    ),

    coloraxis_colorbar=dict(
        title="Sharpe Ratio",
        thickness=15,
        len=0.75
    ),

    margin=dict(l=40, r=40, t=80, b=40)
)

st.plotly_chart(fig_risk, width="stretch")
