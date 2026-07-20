from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.var import compute_var_metrics
from utils.data_loader import load_portfolio_data


engine = load_portfolio_data()
metrics = compute_var_metrics(engine.returns, engine.weights, confidence=0.95, horizon_days=10, simulations=20000)

st.title("Value at Risk")
st.caption("95% and 99% confidence estimates for portfolio losses over a 10-day horizon.")

kpi_cols = st.columns(3)
with kpi_cols[0]:
    st.metric("Historical VaR 95%", f"{metrics['historical_vars']['historical_var_95']:.3f}")
with kpi_cols[1]:
    st.metric("Parametric VaR 95%", f"{metrics['parametric_vars']['parametric_var_95']:.3f}")
with kpi_cols[2]:
    st.metric("Expected Shortfall 95%", f"{metrics['expected_shortfalls']['expected_shortfall_95']:.3f}")

st.dataframe(
    pd.DataFrame(
        {
            "Metric": ["Historical VaR", "Parametric VaR", "Monte Carlo VaR", "Expected Shortfall"],
            "95%": [metrics["historical_vars"]["historical_var_95"], metrics["parametric_vars"]["parametric_var_95"], metrics["monte_carlo_vars"]["monte_carlo_var_95"], metrics["expected_shortfalls"]["expected_shortfall_95"]],
            "99%": [metrics["historical_vars"].get("historical_var_99", 0.0), metrics["parametric_vars"].get("parametric_var_99", 0.0), metrics["monte_carlo_vars"].get("monte_carlo_var_99", 0.0), metrics["expected_shortfalls"].get("expected_shortfall_99", 0.0)],
        }
    )
)

loss_series = pd.Series(metrics["simulated_losses"], name="Simulated Loss")
fig = px.histogram(loss_series, nbins=60, title="Loss Distribution")
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

ci_frame = pd.DataFrame({
    "Confidence Level": ["95%", "99%"],
    "Lower Bound": [metrics["confidence_intervals"]["ci_95"][0], metrics["confidence_intervals"]["ci_99"][0]],
    "Upper Bound": [metrics["confidence_intervals"]["ci_95"][1], metrics["confidence_intervals"]["ci_99"][1]],
})
st.plotly_chart(px.bar(ci_frame, x="Confidence Level", y=["Lower Bound", "Upper Bound"], barmode="group", title="VaR Confidence Intervals"), use_container_width=True)
