from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.correlations import compute_correlation_analysis
from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
analysis = compute_correlation_analysis(engine.returns, engine.benchmark_returns)
correlation_matrix = analysis["correlation_matrix"]
covariance_matrix = analysis["covariance_matrix"]

st.title("Correlation Analysis")
st.caption("Correlation, covariance, rolling correlation, and diversification diagnostics across the portfolio.")

st.dataframe(correlation_matrix.round(3))

fig = px.imshow(correlation_matrix.round(3), title="Correlation Heatmap")
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

st.dataframe(covariance_matrix.round(6))

if engine.benchmark_returns is not None:
    rolling_corr = engine.returns.apply(lambda column: column.rolling(60).corr(engine.benchmark_returns)).dropna()
    st.plotly_chart(px.line(rolling_corr, title="Rolling Correlation with Benchmark"), use_container_width=True)

st.metric("Diversification Score", f"{analysis['diversification_score']:.3f}")
