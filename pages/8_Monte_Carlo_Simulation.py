
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from src.monte_carlo import simulate_gbm, terminal_statistics

st.title("Monte Carlo Portfolio Simulation")

st.write(
    "Simulate potential future portfolio outcomes using "
    "Geometric Brownian Motion and historical risk estimates."
)

# 1. Portfolio settings
tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical estimation period",
    ["1y", "2y", "5y", "10y"],
    index=2
)

initial_value = st.number_input(
    "Initial portfolio value ($)",
    min_value=100.0,
    value=10000.0,
    step=1000.0
)

years = st.slider(
    "Simulation horizon (years)",
    min_value=1,
    max_value=10,
    value=1
)

n_simulations = st.slider(
    "Number of simulations",
    min_value=1000,
    max_value=20000,
    value=5000,
    step=1000
)

confidence = st.slider(
    "Risk confidence level (%)",
    min_value=90,
    max_value=99,
    value=95
) / 100

if not tickers:
    st.warning("Select at least one asset.")
    st.stop()

# 2. Download historical prices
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
    st.error("Insufficient historical observations.")
    st.stop()

returns = prices.pct_change().dropna()

# 3. Portfolio weights
st.subheader("Portfolio Allocation")

raw_weights = []

for ticker in tickers:
    weight = st.slider(
        f"{ticker} allocation",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key=f"mc_{ticker}"
    )
    raw_weights.append(weight)

raw_weights = np.asarray(raw_weights, dtype=float)

if raw_weights.sum() == 0:
    st.error("At least one portfolio weight must be positive.")
    st.stop()

weights = raw_weights / raw_weights.sum()

allocation = pd.DataFrame({
    "Ticker": tickers,
    "Weight": weights
})

st.dataframe(
    allocation.style.format({"Weight": "{:.2%}"}),
    hide_index=True
)

# 4. Estimate annualised parameters
mu_assets = returns.mean().to_numpy() * 252
cov_assets = returns.cov().to_numpy() * 252

mu_portfolio = float(weights @ mu_assets)

sigma_portfolio = float(
    np.sqrt(max(weights @ cov_assets @ weights, 0))
)

st.subheader("Estimated Portfolio Parameters")

c1, c2 = st.columns(2)

c1.metric("Estimated Annual Drift", f"{mu_portfolio:.2%}")
c2.metric("Annualised Volatility", f"{sigma_portfolio:.2%}")


# 5. Monte Carlo simulation

trading_days = 252
n_steps = years * trading_days

paths = simulate_gbm(
    initial_value=initial_value,
    annual_drift=mu_portfolio,
    annual_volatility=sigma_portfolio,
    years=years,
    n_simulations=n_simulations,
    trading_days=trading_days,
    seed=42
)

# 6. Terminal distribution statistics

stats = terminal_statistics(
    paths,
    initial_value,
    confidence
)

terminal_values = paths[-1]

mean_terminal = stats["Mean Terminal Value"]
median_terminal = stats["Median Terminal Value"]
probability_loss = stats["Probability of Loss"]

p05 = stats["5th Percentile"]
p95 = stats["95th Percentile"]

simulated_var = stats["VaR"]
simulated_es = stats["Expected Shortfall"]

# 7. Summary
st.subheader("Monte Carlo Simulation Summary")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Mean Terminal Value",
    f"${mean_terminal:,.2f}"
)

c2.metric(
    "Median Terminal Value",
    f"${median_terminal:,.2f}"
)

c3.metric(
    "Probability of Loss",
    f"{probability_loss:.2%}"
)

c4, c5, c6 = st.columns(3)

c4.metric(
    "5th Percentile Outcome",
    f"${p05:,.2f}"
)

c5.metric(
    "95th Percentile Outcome",
    f"${p95:,.2f}"
)

c6.metric(
    f"{confidence:.0%} Expected Shortfall",
    f"${simulated_es:,.2f}"
)

# 8. Simulated portfolio paths
st.subheader("Simulated Portfolio Paths")

fig_paths = go.Figure()

n_display = min(100, n_simulations)
time_axis = np.arange(n_steps + 1) / trading_days

# Calculate percentile bands across all simulations
p05_path = np.percentile(paths, 5, axis=1)
median_path = np.percentile(paths, 50, axis=1)
p95_path = np.percentile(paths, 95, axis=1)

# Plot individual simulated paths in the background
for i in range(n_display):
    fig_paths.add_trace(
        go.Scatter(
            x=time_axis,
            y=paths[:, i],
            mode="lines",
            line=dict(
                color="rgba(37,99,235,0.08)",
                width=1
            ),
            showlegend=False,
            hoverinfo="skip"
        )
    )

# Upper percentile boundary
fig_paths.add_trace(
    go.Scatter(
        x=time_axis,
        y=p95_path,
        mode="lines",
        name="95th Percentile",
        line=dict(
            color="#2563EB",
            width=1.5,
            dash="dash"
        )
    )
)

# Lower percentile boundary with shaded region
fig_paths.add_trace(
    go.Scatter(
        x=time_axis,
        y=p05_path,
        mode="lines",
        name="5th Percentile",
        line=dict(
            color="#2563EB",
            width=1.5,
            dash="dash"
        ),
        fill="tonexty",
        fillcolor="rgba(37,99,235,0.15)"
    )
)

# Median portfolio value
fig_paths.add_trace(
    go.Scatter(
        x=time_axis,
        y=median_path,
        mode="lines",
        name="Median Portfolio Value",
        line=dict(
            color="#DC2626",
            width=3
        )
    )
)

# Initial investment reference
fig_paths.add_hline(
    y=initial_value,
    line_dash="dot",
    line_color="#4C596A",
    annotation_text=f"Initial Investment: ${initial_value:,.0f}",
    annotation_position="bottom right"
)

fig_paths.update_layout(
    template="plotly_white",
    height=600,
    title="Monte Carlo Portfolio Wealth Paths",
    xaxis_title="Years",
    yaxis_title="Portfolio Value ($)",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(
        l=60,
        r=40,
        t=100,
        b=60
    )
)

st.plotly_chart(fig_paths, width="stretch")

st.caption(
    "The shaded region contains the middle 90% of simulated "
    "portfolio values at each time step. It represents "
    "model-based uncertainty, not a guaranteed outcome range."
)


# 9. Terminal wealth distribution
st.subheader("Distribution of Terminal Portfolio Values")

terminal_df = pd.DataFrame({
    "Terminal Value": terminal_values
})

fig_terminal = px.histogram(
    terminal_df,
    x="Terminal Value",
    nbins=70,
    title="Monte Carlo Terminal Wealth Distribution",
    color_discrete_sequence=["#2563EB"]
)


# Initial investment reference line
fig_terminal.add_vline(
    x=initial_value,
    line_dash="dash",
    line_color="#DC2626",
    line_width=2
)

# Label the initial investment
fig_terminal.add_annotation(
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
        size=12,
        color="#DC2626"
    )
)

fig_terminal.update_layout(
    template="plotly_white",
    height=500,
    xaxis_title="Terminal Portfolio Value ($)",
    yaxis_title="Simulation Count"
)

st.plotly_chart(fig_terminal, width="stretch")

# 10. Interpretation
st.subheader("Model Interpretation")

st.write(
    f"Across {n_simulations:,} simulated paths, the "
    f"estimated probability of finishing below the "
    f"initial investment is {probability_loss:.2%}."
)

st.write(
    f"The median terminal portfolio value is "
    f"${median_terminal:,.2f}, compared with an "
    f"average of ${mean_terminal:,.2f}."
)

st.caption(
    "Simulations assume constant drift and volatility, "
    "normally distributed log-return shocks, continuous "
    "rebalancing and no transaction costs. "
    "Historical estimates are not reliable forecasts "
    "of future market performance."
)
