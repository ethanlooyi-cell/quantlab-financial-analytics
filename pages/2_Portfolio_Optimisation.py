
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize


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


# 7. Minimum-variance portfolio optimisation

n_assets = len(tickers)

# Objective: minimise annualised portfolio variance
def portfolio_variance_fn(w):
    return float(w @ cov @ w)

# All portfolio weights must add up to 1
constraints = [
    {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }
]

# Long-only portfolio: weights between 0 and 1
bounds = [(0, 1)] * n_assets

# Start with an equally weighted portfolio
initial_weights = np.ones(n_assets) / n_assets

# Run constrained optimisation
min_var_result = minimize(
    portfolio_variance_fn,
    x0=initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "ftol": 1e-12,
        "maxiter": 1000
    }
)

if not min_var_result.success:
    st.error(
        f"Minimum-variance optimisation failed: "
        f"{min_var_result.message}"
    )
    st.stop()

# Extract optimal portfolio weights
min_var_weights = min_var_result.x

# Calculate optimal portfolio performance
min_var_return = float(min_var_weights @ mu)

min_var_volatility = np.sqrt(
    max(portfolio_variance_fn(min_var_weights), 0)
)

min_var_sharpe = (
    (min_var_return - risk_free_rate)
    / min_var_volatility
    if min_var_volatility > 0
    else np.nan
)

# Maximum-Sharpe portfolio optimisation

def negative_sharpe(w):
    expected_return = float(w @ mu)
    variance = float(w @ cov @ w)
    volatility = np.sqrt(max(variance, 0))

    if volatility <= 1e-12:
        return 1e6

    return -(expected_return - risk_free_rate) / volatility


max_sharpe_result = minimize(
    negative_sharpe,
    x0=initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "ftol": 1e-12,
        "maxiter": 1000
    }
)

if not max_sharpe_result.success:
    st.error(
        "Maximum-Sharpe optimisation failed: "
        f"{max_sharpe_result.message}"
    )
    st.stop()

max_sharpe_weights = max_sharpe_result.x

max_sharpe_return = float(max_sharpe_weights @ mu)

max_sharpe_volatility = np.sqrt(
    max(float(max_sharpe_weights @ cov @ max_sharpe_weights), 0)
)

max_sharpe_ratio = (
    (max_sharpe_return - risk_free_rate)
    / max_sharpe_volatility
)

# 8. Calculate the efficient frontier

# For long-only portfolios, the maximum achievable
# estimated return is the largest individual asset mean.
target_returns = np.linspace(
    min_var_return,
    float(np.max(mu)),
    60
)

frontier_volatility = []
frontier_returns = []

for target in target_returns:

    frontier_constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        },
        {
            "type": "eq",
            "fun": lambda w, t=target: w @ mu - t
        }
    ]

    result = minimize(
        portfolio_variance_fn,
        x0=min_var_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=frontier_constraints,
        options={
            "ftol": 1e-12,
            "maxiter": 1000
        }
    )

    if result.success:
        frontier_volatility.append(
            np.sqrt(max(result.fun, 0)) * 100
        )
        frontier_returns.append(target * 100)
    else:
        st.warning(
            f"Optimisation failed for target {target:.2%}"
        )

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


# Create the portfolio opportunity set
fig = px.scatter(
    simulation,
    x="Volatility",
    y="Return",
    color="Sharpe Ratio",
    color_continuous_scale="Viridis",
    opacity=0.35,
    title="Portfolio Opportunity Set & Efficient Frontier",
    labels={
        "Volatility": "Annualised Volatility (%)",
        "Return": "Estimated Annual Return (%)"
    }
)

# Draw the efficient frontier above the simulated points

# Create an invisible line for hover information
fig.add_trace(
    go.Scatter(
        x=frontier_volatility,
        y=frontier_returns,
        mode="lines",
        line=dict(
            color="rgba(0,0,0,0)",
            width=15
        ),
        name="Efficient Frontier",
        hovertemplate=(
            "<b>EFFICIENT FRONTIER</b><br>"
            "Volatility: %{x:.2f}%<br>"
            "Target Return: %{y:.2f}%"
            "<extra></extra>"
        ),
        showlegend=False
    )
)

# Draw each frontier segment above the scatter points
for i in range(len(frontier_volatility) - 1):
    fig.add_shape(
        type="line",
        x0=frontier_volatility[i],
        y0=frontier_returns[i],
        x1=frontier_volatility[i + 1],
        y1=frontier_returns[i + 1],
        line=dict(
            color="#EA580C",
            width=5
        ),
        layer="above"
    )

# Ensure simulated points stay in the background
fig.update_traces(
    marker=dict(size=6),
    selector=dict(type="scatter")
)


# Highlight your selected portfolio above all simulated points

# Coordinates of your portfolio
selected_x = portfolio_volatility * 100
selected_y = portfolio_return * 100

# Invisible scatter marker for hover information
fig.add_trace(
    go.Scatter(
        x=[selected_x],
        y=[selected_y],
        mode="markers",
        name="Your Portfolio",
        marker=dict(
            size=42,
            color="rgba(255,0,0,0.01)",
            symbol="circle"
        ),
        customdata=[[sharpe_ratio]],
        hovertemplate=(
            "<b>YOUR PORTFOLIO</b><br>"
            "Annualised Return: %{y:.2f}%<br>"
            "Annualised Volatility: %{x:.2f}%<br>"
            "Sharpe Ratio: %{customdata[0]:.3f}"
            "<extra></extra>"
        ),
        showlegend=False
    )
)

# Add a star as a top-layer annotation
fig.add_annotation(
    x=selected_x,
    y=selected_y,
    text="★",
    showarrow=False,
    font=dict(
        size=36,
        color="#FF2020"
    ),
    xanchor="center",
    yanchor="middle"
)

# Add a label next to the star
fig.add_annotation(
    x=selected_x,
    y=selected_y,
    text="YOUR PORTFOLIO",
    showarrow=False,
    xshift=85,
    yshift=20,
    font=dict(
        size=12,
        color="#C62828"
    ),
    bgcolor="rgba(255,255,255,0.9)",
    borderpad=4
)

# Minimum-variance portfolio coordinates
min_var_x = min_var_volatility * 100
min_var_y = min_var_return * 100

# Invisible marker for hover information
fig.add_trace(
    go.Scatter(
        x=[min_var_x],
        y=[min_var_y],
        mode="markers",
        name="Minimum Variance",
        marker=dict(
            size=42,
            color="rgba(37,99,235,0.01)",
            symbol="circle"
        ),
        customdata=[[min_var_sharpe]],
        hovertemplate=(
            "<b>MINIMUM-VARIANCE PORTFOLIO</b><br>"
            "Volatility: %{x:.2f}%<br>"
            "Annual Return: %{y:.2f}%<br>"
            "Sharpe Ratio: %{customdata[0]:.3f}"
            "<extra></extra>"
        ),
        showlegend=False
    )
)

# Visible blue diamond above simulated points
fig.add_annotation(
    x=min_var_x,
    y=min_var_y,
    text="◆",
    showarrow=False,
    font=dict(
        size=32,
        color="#2563EB"
    ),
    xanchor="center",
    yanchor="middle"
)

# Label to the left of the minimum-variance portfolio
fig.add_annotation(
    x=min_var_x,
    y=min_var_y,
    text="<b>MINIMUM VARIANCE</b>",
    showarrow=False,
    xshift=-95,
    yshift=15,
    xanchor="center",
    yanchor="middle",
    font=dict(
        size=12,
        color="#2563EB"
    ),
    bgcolor="rgba(255,255,255,0.92)",
    borderpad=5
)

# Maximum-Sharpe portfolio coordinates
max_sharpe_x = max_sharpe_volatility * 100
max_sharpe_y = max_sharpe_return * 100

# Invisible marker for hover information
fig.add_trace(
    go.Scatter(
        x=[max_sharpe_x],
        y=[max_sharpe_y],
        mode="markers",
        marker=dict(
            size=42,
            color="rgba(0,0,0,0.01)"
        ),
        customdata=[[max_sharpe_ratio]],
        hovertemplate=(
            "<b>MAXIMUM-SHARPE PORTFOLIO</b><br>"
            "Volatility: %{x:.2f}%<br>"
            "Annual Return: %{y:.2f}%<br>"
            "Sharpe Ratio: %{customdata[0]:.3f}"
            "<extra></extra>"
        ),
        showlegend=False
    )
)

# Visible green marker
fig.add_annotation(
    x=max_sharpe_x,
    y=max_sharpe_y,
    text="◆",
    showarrow=False,
    font=dict(
        size=32,
        color="#059669"
    ),
    xanchor="center",
    yanchor="middle"
)

# Label for maximum-Sharpe portfolio
fig.add_annotation(
    x=max_sharpe_x,
    y=max_sharpe_y,
    text="<b>MAXIMUM SHARPE</b>",
    showarrow=False,
    xshift=100,
    yshift=18,
    font=dict(
        size=12,
        color="#059669"
    ),
    bgcolor="rgba(255,255,255,0.92)",
    borderpad=5
)

fig.update_layout(
    height=600,
    template="plotly_white",
    title_font_size=20
)

fig.update_layout(
    hovermode="closest",
    hoverdistance=30
)

st.plotly_chart(fig, width="stretch")

st.caption(
    "Returns and covariance are estimated from historical data. "
    "The simulated portfolios are long-only and fully invested. "
    "Results are illustrative, not investment forecasts."
)

# 8. Display minimum-variance portfolio

st.subheader("Minimum-Variance Portfolio")

st.write(
    "This portfolio minimises estimated annualised "
    "volatility using historical covariance data."
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Minimum Volatility",
    f"{min_var_volatility:.2%}"
)

c2.metric(
    "Estimated Annual Return",
    f"{min_var_return:.2%}"
)

c3.metric(
    "Sharpe Ratio",
    f"{min_var_sharpe:.3f}"
)

min_var_allocation = pd.DataFrame({
    "Ticker": tickers,
    "Optimal Weight": min_var_weights
})

st.dataframe(
    min_var_allocation.style.format({
        "Optimal Weight": "{:.2%}"
    }),
    hide_index=True,
    width="stretch"
)

st.subheader("Your Portfolio vs Minimum-Variance Portfolio")

comparison = pd.DataFrame({
    "Portfolio": [
        "Your Portfolio",
        "Minimum Variance"
    ],
    "Annual Return": [
        portfolio_return,
        min_var_return
    ],
    "Volatility": [
        portfolio_volatility,
        min_var_volatility
    ],
    "Sharpe Ratio": [
        sharpe_ratio,
        min_var_sharpe
    ]
})

st.dataframe(
    comparison.style.format({
        "Annual Return": "{:.2%}",
        "Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.3f}"
    }),
    hide_index=True,
    width="stretch"
)

# Maximum-Sharpe portfolio results

st.subheader("Maximum-Sharpe Portfolio")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Estimated Annual Return",
    f"{max_sharpe_return:.2%}"
)

c2.metric(
    "Annualised Volatility",
    f"{max_sharpe_volatility:.2%}"
)

c3.metric(
    "Maximum Sharpe Ratio",
    f"{max_sharpe_ratio:.3f}"
)

max_sharpe_allocation = pd.DataFrame({
    "Ticker": tickers,
    "Optimal Weight": max_sharpe_weights
})

st.dataframe(
    max_sharpe_allocation.style.format({
        "Optimal Weight": "{:.2%}"
    }),
    hide_index=True,
    width="stretch"
)
