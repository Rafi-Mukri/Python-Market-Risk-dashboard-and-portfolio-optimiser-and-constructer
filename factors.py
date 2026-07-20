from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression


def compute_return_distribution_statistics(returns: pd.DataFrame) -> dict[str, float]:
    """Compute simple descriptive statistics of the holdings' return distributions.

    These are plain univariate statistics (mean, volatility, skewness, kurtosis, and
    cross-asset dispersion measures) — not factor regression coefficients. They are
    reported separately from the factor exposure model to avoid conflating the two.
    """
    average_daily_return = float(returns.mean().mean())
    average_volatility = float(returns.std().mean())
    average_skewness = float(returns.skew().mean())
    average_kurtosis = float(returns.kurt().mean())
    return_dispersion_across_holdings = float(returns.mean().std())
    volatility_dispersion_across_holdings = float(returns.std().std())
    return {
        "average_daily_return": average_daily_return,
        "average_volatility": average_volatility,
        "average_skewness": average_skewness,
        "average_kurtosis": average_kurtosis,
        "return_dispersion_across_holdings": return_dispersion_across_holdings,
        "volatility_dispersion_across_holdings": volatility_dispersion_across_holdings,
    }


def estimate_multi_factor_exposures(portfolio_returns: pd.Series, factor_returns: pd.DataFrame) -> dict[str, Any]:
    """Estimate genuine factor exposures via returns-based style analysis (Sharpe, 1992).

    Regresses the portfolio's own aggregate daily return series against a set of tradable
    proxy-ETF factor return series (Market, Size, Value, Momentum, Quality, Low Volatility)
    using OLS. The resulting coefficients are real regression betas — the portfolio's
    sensitivity to each factor's daily return — not descriptive statistics of the holdings.
    """
    factor_columns = list(factor_returns.columns)
    aligned = pd.concat([portfolio_returns.rename("portfolio"), factor_returns], axis=1).dropna()

    min_required_observations = len(factor_columns) + 2
    if aligned.empty or aligned.shape[0] < min_required_observations:
        return {
            "exposures": {factor: 0.0 for factor in factor_columns},
            "alpha_daily": 0.0,
            "alpha_annualised": 0.0,
            "r_squared": 0.0,
            "n_observations": int(aligned.shape[0]),
        }

    y = aligned["portfolio"]
    X = sm.add_constant(aligned[factor_columns])
    model = sm.OLS(y, X).fit()
    sklearn_model = LinearRegression().fit(aligned[factor_columns].to_numpy(), y.to_numpy())

    exposures = {factor: float(model.params[factor]) for factor in factor_columns}
    exposures_sklearn = {factor: float(coef) for factor, coef in zip(factor_columns, sklearn_model.coef_)}
    alpha_daily = float(model.params["const"])
    return {
        "exposures": exposures,
        "exposures_sklearn": exposures_sklearn,
        "alpha_daily": alpha_daily,
        "alpha_annualised": alpha_daily * 252,
        "r_squared": float(model.rsquared),
        "n_observations": int(aligned.shape[0]),
    }

