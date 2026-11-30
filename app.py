
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="QuantLab",
    layout="wide"
)

st.title("QuantLab")
st.subheader("Financial Analytics & Risk Dashboard")

ticker = st.text_input(
    "Enter a stock ticker",
    value="NVDA"
).strip().upper()

period = st.selectbox(
    "Historical period",
    ["1y", "2y", "5y"],
    index=1
)

@st.cache_data(ttl=3600)
def load_data(symbol, period):
    df = yf.download(
        symbol,
        period=period,
        auto_adjust=True,
        progress=False
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

if ticker:
    try:
        df = load_data(ticker, period)

        if df.empty:
            st.warning("No price data found.")
            st.stop()

        prices = df["Close"].dropna()
        returns = prices.pct_change().dropna()

        annual_return = returns.mean() * 252
        annual_vol = returns.std() * np.sqrt(252)
        max_drawdown = (
            prices / prices.cummax() - 1
        ).min()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Annualised Mean Return",
            f"{annual_return:.2%}"
        )
        c2.metric(
            "Annualised Volatility",
            f"{annual_vol:.2%}"
        )
        c3.metric(
            "Maximum Drawdown",
            f"{max_drawdown:.2%}"
        )

        st.plotly_chart(
            px.line(
                prices,
                title=f"{ticker} Adjusted Price History"
            ),
            use_container_width=True
        )

        st.plotly_chart(
            px.histogram(
                returns,
                nbins=50,
                title="Distribution of Daily Returns"
            ),
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Unable to load data: {e}")
