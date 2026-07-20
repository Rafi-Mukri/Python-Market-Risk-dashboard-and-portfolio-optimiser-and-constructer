from __future__ import annotations

import streamlit as st

from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
summary = engine.build_overview_metrics()

st.title("Portfolio Overview")
st.caption("Institutional portfolio analytics across market, risk, and attribution views.")

kpi_cols = st.columns(5)
with kpi_cols[0]:
    st.metric("Portfolio Value", f"${summary['portfolio_value']:.2f}")
with kpi_cols[1]:
    st.metric("Daily P&L", f"${summary['daily_pnl']:.2f}")
with kpi_cols[2]:
    st.metric("Weekly P&L", f"${summary['weekly_pnl']:.2f}")
with kpi_cols[3]:
    st.metric("Annual Return", f"{summary['annual_return']:.2%}")
with kpi_cols[4]:
    st.metric("Total Return", f"{summary['total_return']:.2%}")

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(engine.plot_portfolio_value(), use_container_width=True)
with col2:
    st.plotly_chart(engine.plot_cumulative_return(), use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    st.plotly_chart(engine.plot_daily_returns(), use_container_width=True)
with col4:
    st.plotly_chart(engine.plot_asset_allocation(), use_container_width=True)

col5, col6 = st.columns(2)
with col5:
    st.plotly_chart(engine.plot_sector_allocation(), use_container_width=True)
with col6:
    st.plotly_chart(engine.plot_country_allocation(), use_container_width=True)

st.subheader("Portfolio Summary")
st.write({
    "Number of Holdings": summary["number_of_holdings"],
    "Largest Holding": summary["largest_holding"],
    "Cash Allocation": summary["cash_allocation"],
})
