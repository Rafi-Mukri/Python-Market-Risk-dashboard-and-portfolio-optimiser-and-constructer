from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.optimisation import optimise_portfolio
from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
returns = engine.returns

st.title("Portfolio Optimisation")
st.caption("Efficient frontier and portfolio blend diagnostics for risk-adjusted allocation.")

result = optimise_portfolio(returns)
max_sharpe = result["max_sharpe"]
min_variance = result["min_variance"]
frontier = result["frontier"]

kpi_cols = st.columns(3)
with kpi_cols[0]:
    st.metric("Max Sharpe Return", f"{max_sharpe['expected_return']:.2%}")
with kpi_cols[1]:
    st.metric("Min Variance Volatility", f"{min_variance['expected_volatility']:.2%}")
with kpi_cols[2]:
    st.metric("Max Sharpe Sharpe", f"{max_sharpe['sharpe_ratio']:.3f}")

fig = px.scatter(frontier, x="volatility", y="target_return", size="sharpe", title="Efficient Frontier")
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Maximum Sharpe Weights")
    st.dataframe(pd.DataFrame({"Asset": returns.columns, "Weight": max_sharpe["weights"]}).sort_values("Weight", ascending=False))
with col2:
    st.subheader("Minimum Variance Weights")
    st.dataframe(pd.DataFrame({"Asset": returns.columns, "Weight": min_variance["weights"]}).sort_values("Weight", ascending=False))
