from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.risk_metrics import calculate_risk_metrics
from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
metrics = calculate_risk_metrics(engine.returns, engine.weights, engine.benchmark_returns)

st.title("Risk Metrics")
st.caption("Core portfolio risk statistics with explanatory context and historical trend overlays.")

metric_items = [
    ("Annualised Volatility", metrics["annualized_volatility"], "Measures the variability of returns over time.", "danger"),
    ("Beta", metrics["beta"], "Sensitivity of the portfolio to benchmark market moves.", "primary"),
    ("Sharpe Ratio", metrics["sharpe_ratio"], "Reward-to-risk premium relative to volatility.", "success"),
    ("Sortino Ratio", metrics["sortino_ratio"], "Reward-to-downside-risk measure.", "success"),
    ("Treynor Ratio", metrics["treynor_ratio"], "Excess return per unit of systematic risk.", "primary"),
    ("Information Ratio", metrics["information_ratio"], "Portfolio excess return versus benchmark per unit of active risk.", "primary"),
    ("Tracking Error", metrics["tracking_error"], "Annualized active risk relative to the benchmark.", "warning"),
    ("Maximum Drawdown", metrics["max_drawdown"], "Largest peak-to-trough decline in portfolio value.", "danger"),
    ("Downside Deviation", metrics["downside_deviation"], "Volatility of negative returns only.", "warning"),
    ("Skewness", metrics["skewness"], "Asymmetry of the return distribution.", "primary"),
    ("Kurtosis", metrics["kurtosis"], "Tail risk and concentration of extreme returns.", "primary"),
]

for name, value, explanation, _ in metric_items:
    st.metric(name, f"{value:.3f}", help=explanation)

rolling_volatility = engine.portfolio_returns.rolling(60).std() * (252 ** 0.5)
rolling_sharpe = engine.portfolio_returns.rolling(60).mean() / rolling_volatility.replace(0, pd.NA)
trend_frame = pd.DataFrame({"Rolling Volatility": rolling_volatility, "Rolling Sharpe": rolling_sharpe}).dropna()
st.plotly_chart(px.line(trend_frame, title="Historical Trend of Risk Metrics"), use_container_width=True)
