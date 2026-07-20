from __future__ import annotations

import numpy as np
import pandas as pd


def compute_var_metrics(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon_days: int = 10,
    simulations: int = 20000,
    seed: int = 42,
) -> dict[str, float | dict[str, tuple[float, float]] | np.ndarray]:
    if returns.empty:
        return {
            "historical_var": 0.0,
            "parametric_var": 0.0,
            "expected_shortfall": 0.0,
            "historical_vars": {"historical_var_95": 0.0, "historical_var_99": 0.0},
            "parametric_vars": {"parametric_var_95": 0.0, "parametric_var_99": 0.0},
            "monte_carlo_vars": {"monte_carlo_var_95": 0.0, "monte_carlo_var_99": 0.0},
            "expected_shortfalls": {"expected_shortfall_95": 0.0, "expected_shortfall_99": 0.0},
            "confidence_intervals": {"ci_95": (0.0, 0.0), "ci_99": (0.0, 0.0)},
            "simulated_losses": np.zeros(simulations, dtype=float),
        }

    weights = np.asarray(weights, dtype=float)
    portfolio_returns = returns.dot(weights)
    loss_series = -portfolio_returns

    confidence_levels = [0.95, 0.99]
    historical_vars: dict[str, float] = {}
    parametric_vars: dict[str, float] = {}
    monte_carlo_vars: dict[str, float] = {}
    expected_shortfalls: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}

    for level in confidence_levels:
        # VaR at a given confidence level is the loss threshold that is only exceeded
        # (1 - level) of the time, i.e. the `level` quantile of the LOSS distribution
        # (not `1 - level`, which would pick the opposite, mild-outcome tail).
        historical_var = float(loss_series.quantile(level))
        parametric_var = float(np.sqrt(np.var(portfolio_returns)) * np.sqrt(horizon_days) * abs(norm_ppf(1 - level)))
        historical_vars[f"historical_var_{int(level * 100)}"] = abs(historical_var)
        parametric_vars[f"parametric_var_{int(level * 100)}"] = abs(parametric_var)

    rng = np.random.default_rng(seed)
    mean_port = float(np.mean(portfolio_returns))
    std_port = float(np.std(portfolio_returns))
    simulated_losses = -rng.normal(loc=mean_port * horizon_days, scale=std_port * np.sqrt(horizon_days), size=simulations)

    for level in confidence_levels:
        monte_carlo_var = float(np.quantile(simulated_losses, level))
        expected_shortfall = float(simulated_losses[simulated_losses >= monte_carlo_var].mean())
        monte_carlo_vars[f"monte_carlo_var_{int(level * 100)}"] = abs(monte_carlo_var)
        expected_shortfalls[f"expected_shortfall_{int(level * 100)}"] = abs(expected_shortfall)

        bootstrapped = []
        for _ in range(200):
            sample = rng.choice(simulated_losses, size=max(1000, simulations // 2), replace=True)
            bootstrapped.append(float(np.quantile(sample, level)))
        low = float(np.quantile(bootstrapped, 0.025))
        high = float(np.quantile(bootstrapped, 0.975))
        confidence_intervals[f"ci_{int(level * 100)}"] = (abs(low), abs(high))

    return {
        "historical_var": historical_vars["historical_var_95"],
        "parametric_var": parametric_vars["parametric_var_95"],
        "expected_shortfall": abs(expected_shortfalls["expected_shortfall_95"]),
        "historical_vars": historical_vars,
        "parametric_vars": parametric_vars,
        "monte_carlo_vars": monte_carlo_vars,
        "expected_shortfalls": expected_shortfalls,
        "confidence_intervals": confidence_intervals,
        "simulated_losses": simulated_losses,
    }


def norm_ppf(probability: float) -> float:
    return float(np.sqrt(2) * erfinv(2 * probability - 1))


def erfinv(x: float) -> float:
    a = 0.147
    ln_term = np.log(1 - x * x)
    return np.sign(x) * np.sqrt(
        np.sqrt((2 / (np.pi * a) + ln_term / 2) ** 2 - ln_term / a) - (2 / (np.pi * a) + ln_term / 2)
    )
