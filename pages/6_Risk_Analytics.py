
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import norm

st.title("Quantitative Risk Analytics")

st.write(
    "Analyse portfolio downside risk using historical "
    "and parametric risk models."
)

# 1. Portfolio selection
tickers = st.multiselect(
    "Select assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
    ["1y", "2y", "5y", "10y"],
    index=2
)

confidence = st.slider(
    "Confidence level (%)",
    min_value=90,
    max_value=99,
    value=95,
    step=1
) / 100

portfolio_value = st.number_input(
    "Portfolio value ($)",
    min_value=100.0,
    value=10000.0,
    step=1000.0
)

if len(tickers) < 1:
    st.warning("Select at least one asset.")
    st.stop()

# 2. Download historical data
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

if len(prices) < 60:
    st.error("Insufficient historical data.")
    st.stop()

asset_returns = prices.pct_change().dropna()

# 3. Portfolio allocation
st.subheader("Portfolio Allocation")

raw_weights = []

for ticker in tickers:
    weight = st.slider(
        f"{ticker} weight",
        0, 100,
        value=50,
        step=5,
        key=f"risk_{ticker}"
    )
    raw_weights.append(weight)

raw_weights = np.array(raw_weights, dtype=float)

if raw_weights.sum() == 0:
    st.warning("At least one allocation must be positive.")
    st.stop()

weights = raw_weights / raw_weights.sum()

# Fixed-weight, daily-rebalanced portfolio
portfolio_returns = pd.Series(
    asset_returns.to_numpy() @ weights,
    index=asset_returns.index,
    name="Portfolio Return"
)

# 4. Historical VaR and Expected Shortfall
losses = -portfolio_returns

historical_var = np.quantile(
    losses,
    confidence
)

# Empirical tail-loss estimate
historical_es = losses[
    losses >= historical_var
].mean()

# 5. Parametric VaR
daily_mu = portfolio_returns.mean()
daily_sigma = portfolio_returns.std(ddof=1)

z = norm.ppf(confidence)

parametric_var = z * daily_sigma - daily_mu

# 6. Maximum drawdown
wealth = (1 + portfolio_returns).cumprod()

running_peak = wealth.cummax().clip(lower=1)

drawdown = wealth / running_peak - 1

max_drawdown = drawdown.min()

# 7. Risk metrics
st.subheader("Portfolio Risk Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Historical VaR",
    f"${historical_var * portfolio_value:,.2f}"
)

c2.metric(
    "Historical Expected Shortfall",
    f"${historical_es * portfolio_value:,.2f}"
)

c3.metric(
    "Parametric VaR",
    f"${parametric_var * portfolio_value:,.2f}"
)

c4.metric(
    "Maximum Drawdown",
    f"{max_drawdown:.2%}"
)

st.caption(
    f"One-day {confidence:.0%} risk estimates. "
    "VaR and ES are estimated from historical daily returns. "
    "Parametric VaR assumes normally distributed returns. "
    "Dollar values scale percentage losses by the entered "
    "portfolio value and are not forecasts."
)


# 8. Distribution of daily portfolio losses

st.subheader("Distribution of Daily Portfolio Losses")

loss_df = pd.DataFrame({
    "Daily Loss (%)": losses * 100
})

# Create histogram
fig_loss = px.histogram(
    loss_df,
    x="Daily Loss (%)",
    nbins=60,
    title="Historical Daily Loss Distribution",
    color_discrete_sequence=["#2563EB"]
)

# Historical VaR - Red dashed line
fig_loss.add_vline(
    x=historical_var * 100,
    line_color="#DC2626",
    line_width=3,
    line_dash="dash"
)

# Parametric VaR - Blue dotted line
fig_loss.add_vline(
    x=parametric_var * 100,
    line_color="#2563EB",
    line_width=3,
    line_dash="dot"
)

# Historical VaR label - positioned at the top
fig_loss.add_annotation(
    x=historical_var * 100,
    y=1,
    xref="x",
    yref="paper",
    text="<b>Historical VaR</b>",
    showarrow=False,
    xanchor="right",
    yanchor="bottom",
    font=dict(size=12, color="#DC2626")
)

# Parametric VaR label - positioned lower
fig_loss.add_annotation(
    x=parametric_var * 100,
    y=0.85,
    xref="x",
    yref="paper",
    text="<b>Parametric VaR</b>",
    showarrow=False,
    xanchor="left",
    yanchor="bottom",
    font=dict(size=12, color="#2563EB")
)

# Chart formatting
fig_loss.update_layout(
    template="plotly_white",
    height=520,
    xaxis_title="Daily Portfolio Loss (%)",
    yaxis_title="Number of Observations",
    bargap=0.05,
    margin=dict(l=50, r=60, t=90, b=50)
)

# Display chart - IMPORTANT
st.plotly_chart(fig_loss, width="stretch")

# 9. Rolling volatility
st.subheader("Rolling Portfolio Volatility")

rolling_vol = (
    portfolio_returns.rolling(63).std()
    * np.sqrt(252)
)

fig_vol = px.line(
    x=rolling_vol.index,
    y=rolling_vol * 100,
    title="63-Day Rolling Annualised Volatility"
)

fig_vol.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Date",
    yaxis_title="Annualised Volatility (%)"
)

st.plotly_chart(fig_vol, width="stretch")

# 10. Drawdown analysis
st.subheader("Historical Portfolio Drawdowns")

fig_dd = px.area(
    x=drawdown.index,
    y=drawdown * 100,
    title="Portfolio Drawdown Over Time"
)

fig_dd.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Date",
    yaxis_title="Drawdown (%)"
)

st.plotly_chart(fig_dd, width="stretch")
