from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.factors import compute_return_distribution_statistics, estimate_multi_factor_exposures
from utils.data_loader import load_factor_returns, load_portfolio_data

engine = load_portfolio_data()

st.title("Factor Exposure")
st.caption(
    "Genuine factor exposures estimated via returns-based style analysis: the portfolio's own aggregate daily return "
    "series is regressed against tradable proxy-ETF factor returns (Market=SPY, Size=IWM, Value=IWD, Momentum=MTUM, "
    "Quality=QUAL, Low Volatility=USMV), sourced live from Yahoo Finance."
)

try:
    factor_returns = load_factor_returns()
    factor_model = estimate_multi_factor_exposures(engine.portfolio_returns, factor_returns)
    factor_error: str | None = None
except Exception as exc:
    factor_model = None
    factor_error = str(exc)

if factor_error:
    st.warning(f"Could not load factor-proxy ETF data ({factor_error}).")
elif factor_model is not None:
    for factor, value in factor_model["exposures"].items():
        st.metric(factor, f"{value:.3f}")

    exposure_frame = pd.DataFrame(
        {"factor": list(factor_model["exposures"].keys()), "exposure": list(factor_model["exposures"].values())}
    )
    st.dataframe(exposure_frame)

    st.metric("Annualised Alpha", f"{factor_model['alpha_annualised']:.2%}")
    st.metric("R-squared", f"{factor_model['r_squared']:.3f}")
    st.metric("Observations", f"{factor_model['n_observations']}")

st.subheader("Return Distribution Statistics")
st.caption("Plain descriptive statistics of the holdings' return distributions. These are not factor exposures.")
distribution_stats = compute_return_distribution_statistics(engine.returns)
stats_labels = {
    "average_daily_return": "Average Daily Return",
    "average_volatility": "Average Volatility",
    "average_skewness": "Average Skewness",
    "average_kurtosis": "Average Kurtosis",
    "return_dispersion_across_holdings": "Return Dispersion Across Holdings",
    "volatility_dispersion_across_holdings": "Volatility Dispersion Across Holdings",
}
for key, value in distribution_stats.items():
    st.metric(stats_labels[key], f"{value:.4f}")

stats_frame = pd.DataFrame(
    {"statistic": [stats_labels[key] for key in distribution_stats], "value": list(distribution_stats.values())}
)
st.dataframe(stats_frame)
