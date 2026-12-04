
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.monte_carlo import simulate_gbm, terminal_statistics
from src.stress_testing import simulate_bootstrap, stress_scenario

st.title("Portfolio Stress Testing")

st.write(
    "Compare parametric and historical simulation models "
    "and evaluate portfolio performance under adverse scenarios."
)

# Portfolio settings
tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical estimation period",
    ["2y", "5y", "10y"],
    index=1
)

initial_value = st.number_input(
    "Initial portfolio value ($)",
    min_value=100.0,
    value=10000.0,
    step=1000.0
)

years = st.slider("Simulation horizon (years)", 1, 5, 1)

n_simulations = st.slider(
    "Number of simulations",
    1000, 10000, 3000, 1000
)

block_size = st.slider(
    "Block bootstrap length (trading days)",
    2, 30, 10
)

if not tickers:
    st.warning("Select at least one asset.")
    st.stop()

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

if len(prices) < 100:
    st.error("Insufficient historical data.")
    st.stop()

asset_returns = prices.pct_change().dropna()

# Portfolio allocation
st.subheader("Portfolio Allocation")

raw_weights = []

for ticker in tickers:
    weight = st.slider(
        f"{ticker} weight",
        0, 100, 50, 5,
        key=f"stress_{ticker}"
    )
    raw_weights.append(weight)

raw_weights = np.asarray(raw_weights, dtype=float)

if raw_weights.sum() == 0:
    st.error("At least one weight must be positive.")
    st.stop()

weights = raw_weights / raw_weights.sum()

portfolio_returns = asset_returns.to_numpy() @ weights

mu = float(np.mean(portfolio_returns) * 252)
sigma = float(np.std(portfolio_returns, ddof=1) * np.sqrt(252))

# Simulations
st.subheader("Simulation Model Comparison")

gbm_paths = simulate_gbm(
    initial_value=initial_value,
    annual_drift=mu,
    annual_volatility=sigma,
    years=years,
    n_simulations=n_simulations,
    seed=42
)

bootstrap_paths = simulate_bootstrap(
    historical_returns=portfolio_returns,
    initial_value=initial_value,
    years=years,
    n_simulations=n_simulations,
    block_size=1,
    seed=42
)

block_paths = simulate_bootstrap(
    historical_returns=portfolio_returns,
    initial_value=initial_value,
    years=years,
    n_simulations=n_simulations,
    block_size=block_size,
    seed=42
)

models = {
    "GBM": gbm_paths,
    "Historical Bootstrap": bootstrap_paths,
    "Block Bootstrap": block_paths
}

summary_records = []

for name, paths in models.items():
    stats = terminal_statistics(
        paths,
        initial_value,
        confidence=0.95
    )

    summary_records.append({
        "Model": name,
        "Mean Terminal Value": stats["Mean Terminal Value"],
        "Median Terminal Value": stats["Median Terminal Value"],
        "Probability of Loss": stats["Probability of Loss"],
        "95% VaR": stats["VaR"],
        "95% Expected Shortfall": stats["Expected Shortfall"]
    })

summary = pd.DataFrame(summary_records)

st.dataframe(
    summary.style.format({
        "Mean Terminal Value": "${:,.2f}",
        "Median Terminal Value": "${:,.2f}",
        "Probability of Loss": "{:.2%}",
        "95% VaR": "${:,.2f}",
        "95% Expected Shortfall": "${:,.2f}"
    }),
    hide_index=True,
    width="stretch"
)

# Terminal wealth distribution comparison
fig = go.Figure()

colors = {
    "GBM": "#2563EB",
    "Historical Bootstrap": "#0D9488",
    "Block Bootstrap": "#EA580C"
}

for name, paths in models.items():
    fig.add_trace(
        go.Histogram(
            x=paths[-1],
            name=name,
            opacity=0.5,
            marker_color=colors[name],
            histnorm="probability density",
            nbinsx=60
        )
    )

fig.add_vline(
    x=initial_value,
    line_color="#DC2626",
    line_dash="dash"
)


fig.add_annotation(
    x=initial_value,
    y=1,
    xref="x",
    yref="paper",
    text=f"<b>Initial Value: ${initial_value:,.0f}</b>",
    showarrow=False,
    xanchor="left",
    yanchor="bottom",
    xshift=8,
    font=dict(color="#DC2626", size=12)
)

fig.update_layout(
    title="Terminal Wealth Distribution by Simulation Model",
    template="plotly_white",
    height=550,
    barmode="overlay",
    xaxis_title="Terminal Portfolio Value ($)",
    yaxis_title="Probability Density"
)

st.plotly_chart(fig, width="stretch")

# Cumulative distribution comparison
st.subheader("Probability of Portfolio Outcomes")

fig_cdf = go.Figure()

for name, paths in models.items():

    terminal = np.sort(paths[-1])

    probabilities = (
        np.arange(1, len(terminal) + 1)
        / len(terminal)
    )

    fig_cdf.add_trace(
        go.Scatter(
            x=terminal,
            y=probabilities * 100,
            mode="lines",
            name=name,
            line=dict(
                color=colors[name],
                width=2.5
            ),
            hovertemplate=(
                "Terminal Value: $%{x:,.2f}"
                "<br>Probability: %{y:.2f}%"
                "<extra>%{fullData.name}</extra>"
            )
        )
    )

fig_cdf.add_vline(
    x=initial_value,
    line_color="#DC2626",
    line_dash="dash"
)

fig_cdf.add_annotation(
    x=initial_value,
    y=1,
    xref="x",
    yref="paper",
    text=f"<b>Initial Investment: ${initial_value:,.0f}</b>",
    showarrow=False,
    xanchor="left",
    yanchor="bottom",
    xshift=8,
    font=dict(
        color="#DC2626",
        size=12
    )
)

fig_cdf.update_layout(
    title="Cumulative Distribution of Terminal Wealth",
    template="plotly_white",
    height=550,
    xaxis_title="Terminal Portfolio Value ($)",
    yaxis_title="Probability of Finishing Below (%)",
    yaxis_range=[0, 100],
    hovermode="x unified"
)

st.plotly_chart(fig_cdf, width="stretch")

st.caption(
    "The CDF shows the estimated probability that terminal "
    "portfolio wealth is at or below a given value. "
    "Differences between curves reflect the assumptions "
    "of each simulation model."
)


st.caption(
    "Historical bootstrap resamples observed daily returns. "
    "Block bootstrap resamples consecutive historical returns "
    "to preserve some short-term dependence. "
    "All models assume historical estimates remain relevant."
)

# Deterministic stress testing
st.subheader("Deterministic Portfolio Stress Tests")

scenario_name = st.selectbox(
    "Stress scenario",
    [
        "Broad Market Selloff",
        "Technology Sector Crash",
        "Severe Market Crash"
    ]
)

scenario_shocks = {
    "Broad Market Selloff": {
        "NVDA": -0.20, "AAPL": -0.15, "MSFT": -0.15,
        "SPY": -0.12, "GOOGL": -0.18, "AMZN": -0.18,
        "TSLA": -0.25
    },
    "Technology Sector Crash": {
        "NVDA": -0.40, "AAPL": -0.25, "MSFT": -0.25,
        "SPY": -0.15, "GOOGL": -0.30, "AMZN": -0.30,
        "TSLA": -0.45
    },
    "Severe Market Crash": {
        "NVDA": -0.55, "AAPL": -0.40, "MSFT": -0.40,
        "SPY": -0.35, "GOOGL": -0.45, "AMZN": -0.45,
        "TSLA": -0.60
    }
}

shocks = np.array([
    scenario_shocks[scenario_name][ticker]
    for ticker in tickers
])

stress = stress_scenario(
    weights=weights,
    asset_shocks=shocks,
    initial_value=initial_value
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Portfolio Stress Return",
    f"{stress['Portfolio Return']:.2%}"
)

c2.metric(
    "Ending Portfolio Value",
    f"${stress['Ending Value']:,.2f}"
)

c3.metric(
    "Profit / Loss",
    f"${stress['Profit/Loss']:,.2f}"
)

scenario_table = pd.DataFrame({
    "Ticker": tickers,
    "Portfolio Weight": weights,
    "Scenario Shock": shocks,
    "Return Contribution": weights * shocks
})

st.dataframe(
    scenario_table.style.format({
        "Portfolio Weight": "{:.2%}",
        "Scenario Shock": "{:.2%}",
        "Return Contribution": "{:.2%}"
    }),
    hide_index=True,
    width="stretch"
)

st.caption(
    "Stress scenarios are hypothetical, user-independent "
    "assumptions rather than reconstructions of actual crises. "
    "Results represent one-period shocks with fixed starting weights."
)

# Deterministic stress scenario comparison

st.subheader("Stress Scenario Comparison")

scenario_results = []

for name, shock_dict in scenario_shocks.items():

    scenario_asset_shocks = np.array([
        shock_dict[ticker]
        for ticker in tickers
    ])

    result = stress_scenario(
        weights=weights,
        asset_shocks=scenario_asset_shocks,
        initial_value=initial_value
    )

    scenario_results.append({
        "Scenario": name,
        "Portfolio Return (%)": (
            result["Portfolio Return"] * 100
        ),
        "Portfolio Loss ($)": (
            -result["Profit/Loss"]
        ),
        "Ending Value ($)": result["Ending Value"]
    })

scenario_df = pd.DataFrame(scenario_results)

# Plot all scenarios

# Plot all stress scenarios
fig_stress = go.Figure()

fig_stress.add_trace(
    go.Bar(
        x=scenario_df["Portfolio Return (%)"],
        y=scenario_df["Scenario"],
        orientation="h",

        marker=dict(
            color=[
                "#F59E0B",  # Broad Market Selloff
                "#EA580C",  # Technology Sector Crash
                "#DC2626"   # Severe Market Crash
            ]
        ),

        # Clear percentage annotations
        text=[
            f"{value:.2f}%"
            for value in scenario_df["Portfolio Return (%)"]
        ],

        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(
            color="#FFFFFF",
            size=15,
            family="Arial Black"
        ),

        customdata=scenario_df[
            ["Portfolio Loss ($)", "Ending Value ($)"]
        ].to_numpy(),

        hovertemplate=(
            "<b>%{y}</b>"
            "<br>Portfolio Return: %{x:.2f}%"
            "<br>Portfolio Loss: $%{customdata[0]:,.2f}"
            "<br>Ending Value: $%{customdata[1]:,.2f}"
            "<extra></extra>"
        )
    )
)

fig_stress.update_layout(
    title=dict(
        text="Portfolio Performance Under Stress Scenarios",
        font=dict(size=20)
    ),

    template="plotly_white",
    height=430,

    xaxis=dict(
        title="Portfolio Return (%)",
        range=[
            min(
                -10,
                scenario_df["Portfolio Return (%)"].min() * 1.15
            ),
            2
        ],
        zeroline=True,
        zerolinecolor="#64748B",
        zerolinewidth=2,
        showgrid=True,
        gridcolor="#E8EDF2"
    ),

    yaxis=dict(
        title="",
        autorange="reversed",
        tickfont=dict(size=13)
    ),

    margin=dict(
        l=180,
        r=40,
        t=80,
        b=60
    ),

    bargap=0.30,
    showlegend=False
)

# Keep labels inside bars
fig_stress.update_traces(
    constraintext="inside",
    cliponaxis=False
)

st.plotly_chart(fig_stress, width="stretch")

# Comparison table
st.dataframe(
    scenario_df.style.format({
        "Portfolio Return (%)": "{:.2f}%",
        "Portfolio Loss ($)": "${:,.2f}",
        "Ending Value ($)": "${:,.2f}"
    }),
    hide_index=True,
    width="stretch"
)

st.caption(
    "Scenarios represent hypothetical one-period asset shocks. "
    "They are not historical crisis reconstructions or "
    "probability-weighted forecasts."
)
