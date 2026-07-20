from __future__ import annotations

import streamlit as st

from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()

st.title("Holdings")
st.caption("Drill-down analytics for individual positions and their contribution to risk.")
selected = st.selectbox("Select holding", engine.prices.columns)
metrics = engine.get_holding_metrics(selected)

kpi_cols = st.columns(4)
with kpi_cols[0]:
    st.metric("Current Price", f"${metrics['current_price']:.2f}")
with kpi_cols[1]:
    st.metric("Portfolio Weight", f"{metrics['portfolio_weight']:.2%}")
with kpi_cols[2]:
    st.metric("Beta", f"{metrics['beta']:.3f}")
with kpi_cols[3]:
    st.metric("Volatility", f"{metrics['volatility']:.3f}")

st.line_chart(engine.prices[selected].tail(120))
