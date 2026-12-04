
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.optimize import minimize

st.title("Rolling Walk-Forward Analysis")

tickers = st.multiselect(
    "Select assets",
    ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical data",
    ["2y", "5y", "10y"],
    index=1
)

window = st.slider(
    "Training window (trading days)",
    126, 504, 252, step=21
)

rebalance_days = st.selectbox(
    "Re-optimisation interval (trading days)",
    [5, 21, 63],
    index=1
)

cost_rate = st.number_input(
    "Transaction cost (%)",
    min_value=0.0,
    max_value=2.0,
    value=0.10,
    step=0.05
) / 100

rf = st.number_input(
    "Annual risk-free rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=3.0
) / 100

min_cap = int(np.ceil(100 / len(tickers)))

max_weight = st.slider(
    "Maximum allocation per stock (%)",
    min_value=min_cap,
    max_value=100,
    value=max(50, min_cap),
    step=1
) / 100

if len(tickers) < 2:
    st.warning("Select at least two stocks.")
    st.stop()

@st.cache_data(ttl=3600)
def load_data(symbols, period):
    all_symbols = list(dict.fromkeys(list(symbols) + ["SPY"]))
    data = yf.download(
        all_symbols,
        period=period,
        auto_adjust=True,
        progress=False
    )
    return data["Close"]

prices = load_data(tuple(tickers), period)
prices = prices.reindex(columns=tickers + ["SPY"]).dropna()
returns = prices.pct_change().dropna()

if len(returns) <= window:
    st.error("Not enough data for this training window.")
    st.stop()

n = len(tickers)
equal_weights = np.ones(n) / n

bounds = [(0, max_weight)] * n

if n * max_weight < 1:
    st.error("Maximum weight constraint is infeasible.")
    st.stop()

constraints = [{
    "type": "eq",
    "fun": lambda w: np.sum(w) - 1
}]

def optimise(train, strategy):
    mu = train.mean().to_numpy() * 252
    cov = train.cov().to_numpy() * 252

    def variance(w):
        return float(w @ cov @ w)

    if strategy == "Minimum Variance":
        objective = variance
    else:
        def negative_sharpe(w):
            vol = np.sqrt(max(variance(w), 0))
            if vol < 1e-12:
                return 1e6
            return -(w @ mu - rf) / vol

        objective = negative_sharpe

    result = minimize(
        objective,
        equal_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10}
    )

    if not result.success:
        return None

    return result.x

strategies = [
    "Equal Weight",
    "Minimum Variance",
    "Maximum Sharpe",
    "SPY Benchmark"
]

wealth = {s: 100.0 for s in strategies}
holdings = {}
history = []
weight_history = []

# Begin trading after the first training window.
for start in range(window, len(returns), rebalance_days):

    train = returns[tickers].iloc[start-window:start]
    test_block = returns.iloc[
        start:min(start+rebalance_days, len(returns))
    ]

    target_weights = {
        "Equal Weight": equal_weights,
        "Minimum Variance": optimise(train, "Minimum Variance"),
        "Maximum Sharpe": optimise(train, "Maximum Sharpe")
    }

    if any(w is None for w in target_weights.values()):
        st.error("Optimisation failed for one of the windows.")
        st.stop()

    # Rebalance at the start of each test block.
    for strategy, weights in target_weights.items():
        if strategy not in holdings:
            holdings[strategy] = wealth[strategy] * weights.copy()

        current = holdings[strategy]
        current_value = current.sum()

        desired = current_value * weights
        turnover_value = np.abs(desired - current).sum()

        cost = turnover_value * cost_rate
        wealth_after_cost = current_value - cost

        holdings[strategy] = wealth_after_cost * weights

        weight_history.append({
            "Date": test_block.index[0],
            "Strategy": strategy,
            **dict(zip(tickers, weights))
        })

    # Apply subsequent out-of-sample returns.
    for date, daily in test_block.iterrows():

        for strategy in target_weights:
            holdings[strategy] *= (
                1 + daily[tickers].to_numpy()
            )
            wealth[strategy] = holdings[strategy].sum()

        wealth["SPY Benchmark"] *= (1 + daily["SPY"])

        history.append({
            "Date": date,
            **wealth
        })

growth = pd.DataFrame(history).set_index("Date")

st.subheader("Walk-Forward Portfolio Growth")


# Professional strategy colour palette
strategy_colours = {
    "Equal Weight": "#2563EB",
    "Minimum Variance": "#0D9488",
    "Maximum Sharpe": "#EA580C",
    "SPY Benchmark": "#64748B"
}

fig = px.line(
    growth,
    title="Walk-Forward Portfolio Performance",
    color_discrete_map=strategy_colours
)

for trace in fig.data:
    trace.line.width = 2.8

    trace.hovertemplate = (
        "<b>%{fullData.name}</b><br>"
        "Date: %{x|%d %b %Y}<br>"
        "Portfolio Value: $%{y:.2f}"
        "<extra></extra>"
    )

    if trace.name == "SPY Benchmark":
        trace.line.dash = "dash"
        trace.line.width = 2.3

fig.update_layout(
    template="plotly_white",
    hovermode="x unified",
    height=600,
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    legend_title="Strategy",
    margin=dict(l=40, r=40, t=70, b=40)
)

fig.add_hline(
    y=100,
    line_dash="dot",
    line_color="#94A3B8",
    annotation_text="Initial Investment"
)

st.plotly_chart(fig, width="stretch")

st.subheader("Portfolio Performance")

daily_returns = growth.pct_change().dropna()

summary = pd.DataFrame(index=growth.columns)

summary["Cumulative Return"] = growth.iloc[-1] / 100 - 1
summary["Annualised Volatility"] = (
    daily_returns.std() * np.sqrt(252)
)
summary["Sharpe Ratio"] = (
    daily_returns.mean() * 252 - rf
) / summary["Annualised Volatility"].replace(0, np.nan)

peaks = growth.cummax().clip(lower=100)
summary["Maximum Drawdown"] = (
    growth / peaks - 1
).min()

st.dataframe(
    summary.style.format({
        "Cumulative Return": "{:.2%}",
        "Annualised Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.3f}",
        "Maximum Drawdown": "{:.2%}"
    }),
    width="stretch"
)

st.subheader("Portfolio Weights Over Time")

weights_df = pd.DataFrame(weight_history)

selected_strategy = st.selectbox(
    "Strategy",
    ["Minimum Variance", "Maximum Sharpe", "Equal Weight"]
)

selected_weights = (
    weights_df[
        weights_df["Strategy"] == selected_strategy
    ]
    .set_index("Date")[tickers]
)

fig_weights = px.area(
    selected_weights,
    title=f"{selected_strategy} — Portfolio Allocations"
)

fig_weights.update_layout(
    yaxis_title="Portfolio Weight",
    xaxis_title="Date",
    yaxis_tickformat=".0%"
)

st.plotly_chart(fig_weights, width="stretch")

st.caption(
    "Rolling-window estimates use only earlier observations. "
    "Portfolios are rebalanced at each optimisation date. "
    "Costs are approximated from traded notional. "
    "Results exclude taxes, slippage and market impact."
)
