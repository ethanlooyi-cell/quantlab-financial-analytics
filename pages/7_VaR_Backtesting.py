
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from scipy.stats import norm, binomtest, chi2
from src.risk_metrics import (
    kupiec_test,
    christoffersen_test,
    conditional_coverage_test
)

st.title("VaR Backtesting & Statistical Validation")

st.write(
    "Evaluate the calibration of historical and "
    "normal-distribution Value at Risk models."
)

# 1. User inputs
tickers = st.multiselect(
    "Select portfolio assets",
    ["NVDA", "AAPL", "MSFT", "SPY", "GOOGL", "AMZN", "TSLA"],
    default=["NVDA", "AAPL", "MSFT"]
)

period = st.selectbox(
    "Historical period",
    ["2y", "5y", "10y"],
    index=1
)

confidence = st.slider(
    "VaR confidence level (%)",
    min_value=90,
    max_value=99,
    value=95
) / 100

window = st.slider(
    "Rolling estimation window (trading days)",
    min_value=126,
    max_value=504,
    value=252,
    step=21
)

significance = st.selectbox(
    "Statistical significance level",
    [0.01, 0.05, 0.10],
    index=1
)

if len(tickers) < 1:
    st.warning("Select at least one asset.")
    st.stop()

# 2. Download data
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

asset_returns = prices.pct_change().dropna()

if len(asset_returns) <= window:
    st.error("Insufficient observations for rolling backtesting.")
    st.stop()

# 3. Equal-weighted portfolio
weights = np.ones(len(tickers)) / len(tickers)

portfolio_returns = pd.Series(
    asset_returns.to_numpy() @ weights,
    index=asset_returns.index
)

losses = -portfolio_returns

# 4. Rolling one-day-ahead VaR forecasts
records = []

for t in range(window, len(losses)):

    # Historical observations available before day t
    training_losses = losses.iloc[t-window:t]

    # Historical VaR
    historical_var = np.quantile(
        training_losses,
        confidence
    )

    # Parametric normal VaR
    mu = training_losses.mean()
    sigma = training_losses.std(ddof=1)

    normal_var = mu + norm.ppf(confidence) * sigma

    # Realised loss on day t
    actual_loss = losses.iloc[t]

    records.append({
        "Date": losses.index[t],
        "Actual Loss": actual_loss,
        "Historical VaR": historical_var,
        "Normal VaR": normal_var,
        "Historical Exceedance": int(
            actual_loss > historical_var
        ),
        "Normal Exceedance": int(
            actual_loss > normal_var
        )
    })

results = pd.DataFrame(records).set_index("Date")

# 5. Coverage tests
expected_rate = 1 - confidence

def coverage_test(exceedances):
    x = int(exceedances.sum())
    n = len(exceedances)

    test = binomtest(
        x,
        n,
        p=expected_rate,
        alternative="two-sided"
    )

    return {
        "Exceedances": x,
        "Expected Exceedances": n * expected_rate,
        "Observed Rate": x / n,
        "P-value": test.pvalue,
        "Decision": (
            "Reject H0"
            if test.pvalue < significance
            else "Do not reject H0"
        )
    }

historical_test = coverage_test(
    results["Historical Exceedance"]
)

normal_test = coverage_test(
    results["Normal Exceedance"]
)

# Calculate advanced coverage tests

advanced_results = []
transition_results = []

models = {
    "Historical VaR": results["Historical Exceedance"],
    "Normal VaR": results["Normal Exceedance"]
}

for model_name, indicators in models.items():

    uc = kupiec_test(
        indicators,
        expected_rate
    )

    ind = christoffersen_test(indicators)

    # Combined conditional coverage statistic
    cc = conditional_coverage_test(
        indicators,
        expected_rate
    )

    lr_cc = cc["LR CC"]
    cc_p_value = cc["CC p-value"]

    advanced_results.append({
        "Model": model_name,
        "LR UC": uc["LR UC"],
        "UC p-value": uc["UC p-value"],
        "LR IND": ind["LR IND"],
        "IND p-value": ind["IND p-value"],
        "LR CC": lr_cc,
        "CC p-value": cc_p_value
    })

    transition_results.append({
        "Model": model_name,
        "n00": ind["n00"],
        "n01": ind["n01"],
        "n10": ind["n10"],
        "n11": ind["n11"],
        "P(Breach | No Breach)": ind[
            "P(Breach | No Breach)"
        ],
        "P(Breach | Breach)": ind[
            "P(Breach | Breach)"
        ]
    })

advanced_df = pd.DataFrame(advanced_results)
transition_df = pd.DataFrame(transition_results)

# 6. Summary table
st.subheader("VaR Coverage Test Results")

summary = pd.DataFrame({
    "Historical VaR": historical_test,
    "Normal VaR": normal_test
}).T

st.dataframe(
    summary,
    width="stretch"
)

st.caption(
    "H0: The unconditional exceedance probability equals "
    f"{expected_rate:.1%}. "
    "The exact binomial test assumes independent exceedances. "
    "Failure to reject H0 does not prove the model is correct."
)

# 7. Visualise realised losses and forecasts
st.subheader("One-Day-Ahead VaR Forecasts")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Actual Loss"] * 100,
        mode="lines",
        name="Actual Daily Loss",
        line=dict(
            color="#64748B",
            width=1.5
        )
    )
)

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Historical VaR"] * 100,
        mode="lines",
        name="Historical VaR",
        line=dict(
            color="#DC2626",
            width=2
        )
    )
)

fig.add_trace(
    go.Scatter(
        x=results.index,
        y=results["Normal VaR"] * 100,
        mode="lines",
        name="Normal VaR",
        line=dict(
            color="#2563EB",
            width=2,
            dash="dash"
        )
    )
)

# Mark historical VaR exceedances
exceedances = results[
    results["Historical Exceedance"] == 1
]

fig.add_trace(
    go.Scatter(
        x=exceedances.index,
        y=exceedances["Actual Loss"] * 100,
        mode="markers",
        name="Historical VaR Exceedance",
        marker=dict(
            color="#F97316",
            size=8,
            symbol="x"
        )
    )
)

fig.update_layout(
    template="plotly_white",
    height=600,
    title="Rolling VaR Forecasts vs Realised Losses",
    xaxis_title="Date",
    yaxis_title="Daily Loss (%)",
    hovermode="x unified"
)

fig.update_traces(
    selector=dict(name="Actual Daily Loss"),
    line=dict(width=0.8, color="#94A3B8")
)

fig.update_xaxes(
    rangeslider_visible=True
)

st.plotly_chart(fig, width="stretch")

# 8. Model comparison
st.subheader("Model Calibration Comparison")

comparison = pd.DataFrame({
    "Model": ["Historical VaR", "Normal VaR"],
    "Observed Exceedance Rate": [
        historical_test["Observed Rate"],
        normal_test["Observed Rate"]
    ],
    "Expected Exceedance Rate": [
        expected_rate,
        expected_rate
    ]
})

fig_comparison = go.Figure()

fig_comparison.add_trace(
    go.Bar(
        x=comparison["Model"],
        y=comparison["Observed Exceedance Rate"] * 100,
        marker_color=["#DC2626", "#2563EB"],
        name="Observed"
    )
)

fig_comparison.add_hline(
    y=expected_rate * 100,
    line_dash="dash",
    line_color="#64748B",
    annotation_text="Expected Exceedance Rate"
)

fig_comparison.update_layout(
    template="plotly_white",
    height=450,
    title="Observed vs Expected VaR Exceedance Rates",
    yaxis_title="Exceedance Rate (%)",
    xaxis_title="VaR Model"
)

st.plotly_chart(fig_comparison, width="stretch")


# 9. Advanced VaR backtesting results

st.subheader("Advanced VaR Statistical Tests")

st.write(
    "Likelihood-ratio tests of unconditional coverage, "
    "first-order independence and conditional coverage."
)

st.dataframe(
    advanced_df.style.format({
        "LR UC": "{:.3f}",
        "UC p-value": "{:.4f}",
        "LR IND": "{:.3f}",
        "IND p-value": "{:.4f}",
        "LR CC": "{:.3f}",
        "CC p-value": "{:.4f}"
    }),
    hide_index=True,
    width="stretch"
)

st.subheader("Exceedance Transition Analysis")

st.dataframe(
    transition_df.style.format({
        "P(Breach | No Breach)": "{:.2%}",
        "P(Breach | Breach)": "{:.2%}"
    }),
    hide_index=True,
    width="stretch"
)

# Display decisions

st.subheader("Hypothesis Test Decisions")

def decision(p):
    if pd.isna(p):
        return "Unavailable"
    return "Reject H0" if p < significance else "Do not reject H0"

decision_df = advanced_df[["Model"]].copy()

decision_df["Unconditional Coverage"] = (
    advanced_df["UC p-value"].apply(decision)
)

decision_df["Independence"] = (
    advanced_df["IND p-value"].apply(decision)
)

decision_df["Conditional Coverage"] = (
    advanced_df["CC p-value"].apply(decision)
)

st.dataframe(
    decision_df,
    hide_index=True,
    width="stretch"
)

# Statistical interpretation
st.subheader("Statistical Interpretation")

for _, row in advanced_df.iterrows():

    st.markdown(f"**{row['Model']}**")

    uc_p = row["UC p-value"]
    ind_p = row["IND p-value"]
    cc_p = row["CC p-value"]

    if uc_p < significance:
        st.write(
            "Unconditional coverage: Reject H0. "
            "The observed exceedance frequency differs "
            "significantly from the expected frequency."
        )
    else:
        st.write(
            "Unconditional coverage: Do not reject H0. "
            "There is insufficient evidence of an "
            "incorrect exceedance frequency."
        )

    if pd.isna(ind_p):
        st.write(
            "Independence: The test is unavailable "
            "because transition data are insufficient."
        )
    elif ind_p < significance:
        st.write(
            "Independence: Reject H0. "
            "There is evidence of first-order dependence "
            "between consecutive VaR exceedances."
        )
    else:
        st.write(
            "Independence: Do not reject H0. "
            "There is insufficient evidence of "
            "first-order dependence."
        )

    if pd.isna(cc_p):
        st.write(
            "Conditional coverage: Test unavailable."
        )
    elif cc_p < significance:
        st.write(
            "Conditional coverage: Reject H0. "
            "The joint calibration and independence "
            "requirements are not supported."
        )
    else:
        st.write(
            "Conditional coverage: Do not reject H0. "
            "The test does not detect a significant "
            "violation of the joint requirements."
        )

    st.divider()

st.caption(
    "Likelihood-ratio p-values use asymptotic chi-square "
    "approximations. Results may be unreliable with very "
    "few exceedances or short backtesting samples."
)

# 10. Exceedance clustering heatmap

st.subheader("VaR Exceedance Clustering")

selected_model = st.selectbox(
    "Select VaR model",
    ["Historical VaR", "Normal VaR"],
    key="clustering_model"
)

indicator_column = (
    "Historical Exceedance"
    if selected_model == "Historical VaR"
    else "Normal Exceedance"
)

clustering = pd.DataFrame({
    "Date": results.index,
    "Exceedance": results[indicator_column].values
})

clustering["Year"] = clustering["Date"].dt.year
clustering["Month"] = clustering["Date"].dt.month


monthly = (
    clustering
    .groupby(["Year", "Month"])
    .agg(
        Breaches=("Exceedance", "sum"),
        Observations=("Exceedance", "size")
    )
    .reset_index()
)

monthly["Breach Rate"] = (
    100 * monthly["Breaches"] / monthly["Observations"]
)

heatmap_metric = st.radio(
    "Heatmap metric",
    ["Breach Count", "Breach Rate (%)"],
    horizontal=True
)

value_column = (
    "Breaches"
    if heatmap_metric == "Breach Count"
    else "Breach Rate"
)


# Prepare heatmap data

month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

heatmap_data = monthly.pivot(
    index="Year",
    columns="Month",
    values=value_column
).reindex(columns=range(1, 13))

# Use categorical labels for both axes
heatmap_data.index = heatmap_data.index.astype(str)
heatmap_data.columns = month_names

# Missing months remain NaN, not zero
fig_heatmap = px.imshow(
    heatmap_data,
    color_continuous_scale="YlOrRd",
    aspect="auto",
    labels={
        "x": "Month",
        "y": "Year",
        "color": heatmap_metric
    },
    title=f"{selected_model} — Monthly {heatmap_metric}"
)

fig_heatmap.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Month",
    yaxis_title="Year",
    coloraxis_colorbar=dict(
        title=heatmap_metric
    ),
    margin=dict(
        l=50,
        r=50,
        t=70,
        b=50
    )
)

fig_heatmap.update_yaxes(
    type="category",
    autorange="reversed"
)

st.plotly_chart(fig_heatmap, width="stretch")
