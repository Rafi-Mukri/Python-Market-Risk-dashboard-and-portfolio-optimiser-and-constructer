from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rolling_correlation(series_a: pd.Series, series_b: pd.Series, window: int = 60) -> pd.Series:
    return series_a.rolling(window).corr(series_b)


def compute_correlation_analysis(returns: pd.DataFrame, benchmark_returns: pd.Series | None = None) -> dict[str, pd.DataFrame | float]:
    correlation_matrix = returns.corr()
    covariance_matrix = returns.cov()
    diversification_score = float(1 - correlation_matrix.replace(1.0, np.nan).mean().mean())
    rolling_correlations: dict[str, pd.Series] = {}
    if benchmark_returns is not None:
        rolling_correlations["benchmark"] = returns.apply(lambda column: column.rolling(60).corr(benchmark_returns))
    return {
        "correlation_matrix": correlation_matrix,
        "covariance_matrix": covariance_matrix,
        "diversification_score": diversification_score,
        "rolling_correlations": rolling_correlations,
    }
