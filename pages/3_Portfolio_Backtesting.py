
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

# Backtesting assumptions
st.subheader("Backtesting Settings")

rebalancing = st.selectbox(
    "Rebalancing frequency",
    ["Buy and Hold", "Monthly", "Daily"],
    index=1
)

transaction_cost = st.number_input(
    "Transaction cost (% of traded value)",
    min_value=0.0,
    max_value=2.0,
    value=0.10,
    step=0.05,
    format="%.2f"
) / 100

st.caption(
    "Transaction costs are charged on traded notional. "
    "For example, 0.10% means $0.10 per $100 traded."
)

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

# Backtest a portfolio with configurable rebalancing
def backtest_portfolio(
    asset_returns,
    target_weights,
    rebalancing,
    transaction_cost
):
    target_weights = np.asarray(
        target_weights, dtype=float
    )

    n_assets = len(target_weights)

    # Start with $100
    holdings = 100 * target_weights.copy()

    # Charge initial purchase costs
    initial_cost = 100 * transaction_cost
    holdings *= (100 - initial_cost) / 100

    portfolio_values = []

    for i, (date, daily_returns) in enumerate(
        asset_returns.iterrows()
    ):
        # Apply daily market returns
        holdings *= (1 + daily_returns.to_numpy())

        current_value = holdings.sum()

        # Determine whether to rebalance at the
        # close of this trading day
        rebalance_now = False

        if rebalancing == "Daily":
            rebalance_now = True

        elif rebalancing == "Monthly":
            if i + 1 < len(asset_returns):
                next_date = asset_returns.index[i + 1]

                rebalance_now = (
                    date.to_period("M")
                    != next_date.to_period("M")
                )

        if rebalance_now and i < len(asset_returns) - 1:
            # Desired holdings before transaction costs
            desired_holdings = current_value * target_weights

            # Approximate one-way turnover
            traded_value = np.abs(
                desired_holdings - holdings
            ).sum()

            cost = traded_value * transaction_cost

            # Deduct transaction costs and rebalance
            current_value -= cost
            holdings = current_value * target_weights

        portfolio_values.append(current_value)

    return pd.Series(
        portfolio_values,
        index=asset_returns.index
    )


# Run the three portfolio strategies
growth = pd.DataFrame(index=test.index)

for name, weights in strategies.items():
    growth[name] = backtest_portfolio(
        test[tickers],
        weights,
        rebalancing,
        transaction_cost
    )

# Benchmark: buy and hold SPY
# Initial purchase cost is included
growth["SPY Benchmark"] = (
    100
    * (1 - transaction_cost)
    * (1 + test["SPY"]).cumprod()
)

# Derive daily portfolio returns from portfolio values
test_returns = growth.pct_change()

# Include initial investment-to-first-observation return
first_returns = growth.iloc[0] / 100 - 1
test_returns.iloc[0] = first_returns

st.subheader("Out-of-Sample Portfolio Performance")


# Professional colour-blind-friendly chart
strategy_colours = {
    "Equal Weight": "#2563EB",
    "Minimum Variance": "#0D9488",
    "Maximum Sharpe": "#EA580C",
    "SPY Benchmark": "#64748B"
}

fig = px.line(
    growth,
    title="Out-of-Sample Portfolio Performance",
    color_discrete_map=strategy_colours
)

fig.update_traces(
    hovertemplate=(
        "<b>%{fullData.name}</b><br>"
        "Date: %{x|%d %b %Y}<br>"
        "Portfolio Value: $%{y:.2f}"
        "<extra></extra>"
    )
)

for trace in fig.data:
    trace.line.width = 2.8

    if trace.name == "SPY Benchmark":
        trace.line.dash = "dash"
        trace.line.width = 2.3

fig.update_layout(
    template="plotly_white",
    height=550,
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    legend_title="Strategy",
    hovermode="x unified",
    margin=dict(l=40, r=40, t=70, b=40)
)

fig.add_hline(
    y=100,
    line_dash="dot",
    line_color="#94A3B8",
    annotation_text="Initial Investment"
)

st.plotly_chart(fig, width="stretch")


# Performance statistics
summary = pd.DataFrame(index=growth.columns)

# Total realised return over the testing period
summary["Cumulative Return"] = (
    growth.iloc[-1] / 100 - 1
)

# Annualised realised volatility
summary["Annualised Volatility"] = (
    test_returns.std() * np.sqrt(252)
)

# Historical annualised Sharpe ratio
summary["Sharpe Ratio"] = (
    (test_returns.mean() * 252 - risk_free_rate)
    / summary["Annualised Volatility"].replace(0, np.nan)
)

# Maximum drawdown, including initial capital
wealth_with_initial = pd.concat([
    pd.DataFrame(
        [np.full(len(growth.columns), 100.0)],
        columns=growth.columns,
        index=["Initial"]
    ),
    growth
])

running_peak = wealth_with_initial.cummax()

drawdown = wealth_with_initial / running_peak - 1

summary["Maximum Drawdown"] = drawdown.min()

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
