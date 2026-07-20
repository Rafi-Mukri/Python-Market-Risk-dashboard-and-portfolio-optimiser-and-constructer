from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
portfolio_returns = engine.portfolio_returns
benchmark_returns = engine.benchmark_returns

st.title("Performance Analytics")
st.caption("Rolling performance, volatility, and return distribution diagnostics.")

rolling_return = portfolio_returns.rolling(30).mean()
rolling_volatility = portfolio_returns.rolling(30).std() * np.sqrt(252)
rolling_sharpe = rolling_return / rolling_volatility.replace(0, np.nan)

performance_frame = pd.DataFrame({
    "Rolling Return": rolling_return,
    "Rolling Volatility": rolling_volatility,
    "Rolling Sharpe Ratio": rolling_sharpe,
})
fig = px.line(performance_frame, title="Rolling Performance")
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

if benchmark_returns is not None:
    beta_series = portfolio_returns.rolling(60).cov(benchmark_returns).div(benchmark_returns.rolling(60).var().replace(0, np.nan))
    alpha_series = rolling_return - (beta_series * benchmark_returns.rolling(60).mean())
    info_ratio_series = (portfolio_returns - benchmark_returns).rolling(60).mean() / (portfolio_returns - benchmark_returns).rolling(60).std().replace(0, np.nan)
    rolling_metrics = pd.DataFrame({"Rolling Beta": beta_series, "Rolling Alpha": alpha_series, "Rolling Information Ratio": info_ratio_series})
    st.plotly_chart(px.line(rolling_metrics, title="Rolling Risk-Adjusted Metrics"), use_container_width=True)

hist = px.histogram(portfolio_returns, nbins=60, title="Return Distribution")
hist.update_layout(template="plotly_dark")
st.plotly_chart(hist, use_container_width=True)
