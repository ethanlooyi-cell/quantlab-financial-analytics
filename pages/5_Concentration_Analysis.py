
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.optimize import minimize

st.title("Portfolio Concentration Analysis")
st.write(
    "Does limiting individual stock exposure improve "
    "out-of-sample risk-adjusted performance?"
)

tickers = st.multiselect(
    "Select stocks",
    ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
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

if len(tickers) < 2:
    st.warning("Select at least two stocks.")
    st.stop()

caps = [0.50, 0.75, 1.00]

@st.cache_data(ttl=3600)
def load_data(symbols, period):
    data = yf.download(
        list(symbols),
        period=period,
        auto_adjust=True,
        progress=False
    )
    return data["Close"]

prices = load_data(tuple(tickers), period)
prices = prices.reindex(columns=tickers).dropna()
returns = prices.pct_change().dropna()

if len(returns) <= window:
    st.error("Insufficient historical data.")
    st.stop()

n = len(tickers)
equal_weights = np.ones(n) / n

# Optimise maximum Sharpe with a concentration cap
def optimise(train, cap):
    mu = train.mean().to_numpy() * 252
    cov = train.cov().to_numpy() * 252

    def objective(w):
        volatility = np.sqrt(
            max(float(w @ cov @ w), 0)
        )

        if volatility < 1e-12:
            return 1e6

        return -(
            (float(w @ mu) - rf) / volatility
        )

    result = minimize(
        objective,
        x0=equal_weights,
        method="SLSQP",
        bounds=[(0, cap)] * n,
        constraints=[{
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }],
        options={
            "maxiter": 1000,
            "ftol": 1e-10
        }
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x

from src.portfolio_math import rebalance_holdings

# Run three concentration-cap strategies
wealth = {cap: 100.0 for cap in caps}
holdings = {}
history = []
turnover_records = []
weight_records = []

for start in range(window, len(returns), rebalance_days):

    train = returns.iloc[start-window:start]

    test_block = returns.iloc[
        start:min(start+rebalance_days, len(returns))
    ]

    for cap in caps:
        if n * cap < 1:
            continue

        target = optimise(train, cap)

        # Initialise portfolio as cash before first purchase
        if cap not in holdings:
            holdings[cap] = np.zeros(n)

            # Initial purchase costs
            initial_value = wealth[cap] / (1 + cost_rate)
            holdings[cap] = initial_value * target

            traded_value = initial_value
            cost = traded_value * cost_rate
        else:
            holdings[cap], traded_value, cost = (
                rebalance_holdings(
                    holdings[cap],
                    target,
                    cost_rate
                )
            )

        
        # Record trading activity at each rebalance

        # Wealth before trading, including initial purchases
        value_before_trade = traded_value + (
            holdings[cap].sum()
            if cap not in wealth
            else 0
        )

        # Use pre-trade wealth plus transaction costs
        # since post-trade wealth = pre-trade wealth - cost
        pre_trade_wealth = holdings[cap].sum() + cost

        turnover_pct = (
            traded_value / pre_trade_wealth
            if pre_trade_wealth > 0
            else 0
        )

        turnover_records.append({
            "Date": test_block.index[0],
            "Cap": f"{int(cap*100)}% Cap",
            "Turnover ($)": traded_value,
            "Cost ($)": cost,
            "Turnover (%)": turnover_pct
        })

        weight_records.append({
            "Date": test_block.index[0],
            "Cap": f"{int(cap*100)}% Cap",
            **dict(zip(tickers, target))
        })

    for date, daily in test_block.iterrows():
        daily_vector = daily.to_numpy()

        for cap in caps:
            holdings[cap] *= (1 + daily_vector)
            wealth[cap] = holdings[cap].sum()

        history.append({
            "Date": date,
            **{
                f"{int(cap*100)}% Cap": wealth[cap]
                for cap in caps
            }
        })

growth = pd.DataFrame(history).set_index("Date")

# Growth chart
st.subheader("Out-of-Sample Portfolio Growth")

colours = {
    "50% Cap": "#0D9488",
    "75% Cap": "#2563EB",
    "100% Cap": "#EA580C"
}

fig = px.line(
    growth,
    title="Maximum-Sharpe Strategies by Concentration Limit",
    color_discrete_map=colours
)

fig.update_layout(
    template="plotly_white",
    hovermode="x unified",
    height=550,
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    legend_title="Concentration Limit"
)

for trace in fig.data:
    trace.line.width = 2.8
    trace.hovertemplate = (
        "<b>%{fullData.name}</b><br>"
        "Date: %{x|%d %b %Y}<br>"
        "Portfolio Value: $%{y:.2f}"
        "<extra></extra>"
    )

st.plotly_chart(fig, width="stretch")

# Performance metrics
daily_returns = growth.pct_change()

# Include the initial investment-to-first-day return
daily_returns.iloc[0] = growth.iloc[0] / 100 - 1

summary = pd.DataFrame(index=growth.columns)

summary["Cumulative Return"] = growth.iloc[-1] / 100 - 1
summary["Annualised Volatility"] = (
    daily_returns.std() * np.sqrt(252)
)

summary["Sharpe Ratio"] = (
    daily_returns.mean() * 252 - rf
) / summary["Annualised Volatility"].replace(0, np.nan)

initial_row = pd.DataFrame(
    [np.full(len(growth.columns), 100.0)],
    columns=growth.columns,
    index=["Initial"]
)

wealth_path = pd.concat([initial_row, growth])

summary["Maximum Drawdown"] = (
    wealth_path / wealth_path.cummax() - 1
).min()

st.subheader("Concentration Comparison")

st.dataframe(
    summary.style.format({
        "Cumulative Return": "{:.2%}",
        "Annualised Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.3f}",
        "Maximum Drawdown": "{:.2%}"
    }),
    width="stretch"
)

# Trading activity
turnover_df = pd.DataFrame(turnover_records)

# Exclude initial purchases from rebalancing analysis
rebalance_only = (
    turnover_df
    .sort_values("Date")
    .loc[
        lambda df: df.groupby("Cap").cumcount() > 0
    ]
    .copy()
)

# Transaction cost comparison
st.subheader("Transaction Cost Comparison")

cost_summary = turnover_df.groupby("Cap")[
    ["Turnover ($)", "Cost ($)"]
].sum()

st.dataframe(
    cost_summary.style.format("${:,.2f}"),
    width="stretch"
)

st.caption(
    "Turnover includes initial purchases. Dollar values "
    "are based on a starting portfolio value of $100. "
    "The model assumes fractional holdings, proportional "
    "transaction costs and execution at observed prices."
)

# Turnover comparison

st.subheader("Portfolio Turnover Analysis")

turnover_summary = turnover_df.groupby("Cap").agg(
    Average_Turnover=("Turnover (%)", "mean"),
    Maximum_Turnover=("Turnover (%)", "max"),
    Total_Transaction_Cost=("Cost ($)", "sum")
)

st.dataframe(
    turnover_summary.style.format({
        "Average_Turnover": "{:.2%}",
        "Maximum_Turnover": "{:.2%}",
        "Total_Transaction_Cost": "${:,.2f}"
    }),
    width="stretch"
)

# Visualise turnover at each rebalance
fig_turnover = px.line(
    rebalance_only,
    x="Date",
    y="Turnover (%)",
    color="Cap",
    title="Portfolio Turnover Over Time",
    color_discrete_map={
        "50% Cap": "#0D9488",
        "75% Cap": "#2563EB",
        "100% Cap": "#EA580C"
    }
)

fig_turnover.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Date",
    yaxis_title="Turnover (% of Portfolio)",
    yaxis_tickformat=".0%",
    legend_title="Concentration Limit"
)

st.plotly_chart(fig_turnover, width="stretch")

# Portfolio concentration analysis

st.subheader("Portfolio Concentration Over Time")

weights_df = pd.DataFrame(weight_records)

weights_df["Maximum Weight"] = weights_df[tickers].max(axis=1)

fig_concentration = px.line(
    weights_df,
    x="Date",
    y="Maximum Weight",
    color="Cap",
    title="Largest Individual Stock Allocation",
    color_discrete_map={
        "50% Cap": "#0D9488",
        "75% Cap": "#2563EB",
        "100% Cap": "#EA580C"
    }
)

fig_concentration.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Date",
    yaxis_title="Largest Portfolio Weight",
    yaxis_tickformat=".0%",
    legend_title="Concentration Limit"
)

st.plotly_chart(fig_concentration, width="stretch")
