from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_risk_metrics(
    returns: pd.DataFrame,
    weights: np.ndarray,
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    if returns.empty:
        return {
            "annualized_volatility": 0.0,
            "beta": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "treynor_ratio": 0.0,
            "information_ratio": 0.0,
            "tracking_error": 0.0,
            "max_drawdown": 0.0,
            "downside_deviation": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
        }

    weights = np.asarray(weights, dtype=float)
    portfolio_returns = returns.dot(weights)
    annualized_volatility = portfolio_returns.std() * np.sqrt(252)
    mean_return = portfolio_returns.mean() * 252
    sharpe_ratio = mean_return / annualized_volatility if annualized_volatility else np.nan

    downside_returns = portfolio_returns[portfolio_returns < 0]
    downside_deviation = downside_returns.std() * np.sqrt(252) if not downside_returns.empty else 0.0
    sortino_ratio = mean_return / downside_deviation if downside_deviation else 0.0

    cumulative_value = (1 + portfolio_returns).cumprod()
    running_max = cumulative_value.cummax()
    drawdown_series = 1 - cumulative_value / running_max
    max_drawdown = float(drawdown_series.max())

    beta = 0.0
    treynor_ratio = 0.0
    information_ratio = 0.0
    tracking_error = 0.0
    if benchmark_returns is not None:
        benchmark_series = benchmark_returns.reindex(portfolio_returns.index).dropna()
        portfolio_series = portfolio_returns.reindex(benchmark_series.index).dropna()
        if benchmark_series.std() != 0:
            beta = float(portfolio_series.cov(benchmark_series) / benchmark_series.var())
            treynor_ratio = float((portfolio_series.mean() * 252 - risk_free_rate) / beta) if beta else 0.0
        if benchmark_series.std() != 0:
            tracking_error = float((portfolio_series - benchmark_series).std() * np.sqrt(252))
            information_ratio = float((portfolio_series.mean() - benchmark_series.mean()) / tracking_error) if tracking_error else 0.0

    return {
        "annualized_volatility": float(annualized_volatility),
        "beta": beta,
        "sharpe_ratio": float(sharpe_ratio),
        "sortino_ratio": float(sortino_ratio),
        "treynor_ratio": float(treynor_ratio),
        "information_ratio": float(information_ratio),
        "tracking_error": float(tracking_error),
        "max_drawdown": max_drawdown,
        "downside_deviation": float(downside_deviation),
        "skewness": float(portfolio_returns.skew()),
        "kurtosis": float(portfolio_returns.kurt()),
    }
