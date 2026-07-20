from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def estimate_shrinkage_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Estimate a well-conditioned annualised covariance matrix using Ledoit-Wolf shrinkage.

    Sample covariance matrices become noisy and ill-conditioned once the number of
    assets approaches the number of return observations. Mean-variance optimisation
    then chases spurious low-risk combinations that do not hold up going forward.
    Shrinking the sample covariance toward a structured target fixes this without
    needing more history.
    """
    values = returns.to_numpy(dtype=float)
    if values.shape[0] < 3 or values.shape[1] < 2:
        return returns.cov().to_numpy() * 252
    try:
        estimator = LedoitWolf().fit(values)
        return estimator.covariance_ * 252
    except Exception:
        return returns.cov().to_numpy() * 252


def shrink_expected_returns(annualised_returns: pd.Series, shrinkage: float = 0.35) -> pd.Series:
    """Blend noisy historical mean returns toward the cross-sectional average.

    Raw historical means are extremely noisy return estimators; a small sample of
    daily data can imply wildly different annualised returns for fundamentally
    similar assets. Shrinking each estimate toward the universe average reduces
    the optimiser's tendency to chase estimation noise rather than real signal.
    """
    shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
    grand_mean = float(annualised_returns.mean())
    return (1.0 - shrinkage) * annualised_returns + shrinkage * grand_mean


def compute_portfolio_overlap(builder_tickers: list[str], current_tickers: list[str]) -> dict[str, Any]:
    """Summarise how much a builder allocation overlaps with the current portfolio's active holdings."""
    builder_set = set(builder_tickers)
    current_set = set(current_tickers)
    overlap_tickers = sorted(builder_set & current_set)
    overlap_ratio = (len(overlap_tickers) / len(builder_set)) if builder_set else 0.0
    return {
        "overlap_tickers": overlap_tickers,
        "overlap_count": len(overlap_tickers),
        "builder_count": len(builder_set),
        "current_count": len(current_set),
        "overlap_ratio": overlap_ratio,
    }


def align_weights_to_assets(weights: np.ndarray, asset_names: list[str], fallback_weights: np.ndarray | None = None) -> np.ndarray:
    """Align a weights vector to the requested asset universe without silently mixing mismatched universes."""
    weights = np.asarray(weights, dtype=float)
    if len(weights) == len(asset_names):
        return weights / weights.sum()

    if fallback_weights is None:
        fallback_weights = np.full(len(asset_names), 1 / len(asset_names), dtype=float)
    else:
        fallback_weights = np.asarray(fallback_weights, dtype=float)
        if len(fallback_weights) != len(asset_names):
            fallback_weights = np.full(len(asset_names), 1 / len(asset_names), dtype=float)
    return fallback_weights / fallback_weights.sum()


def build_optimal_portfolio_from_scratch(
    returns: pd.DataFrame,
    target_return: float | None = None,
    risk_free_rate: float = 0.0,
    max_weight: float = 0.35,
    min_weight: float = 0.0,
    min_expected_return: float | None = None,
    volatility_floor: float = 0.0,
    sector_constraints: dict[str, float] | None = None,
    asset_metadata: dict[str, dict[str, Any]] | None = None,
    max_positions: int | None = None,
    use_shrinkage: bool = True,
    return_shrinkage: float = 0.35,
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct a fresh, fully allocated allocation from the selected universe with no dependence on existing holdings."""
    result = optimise_portfolio(
        returns,
        target_return=target_return,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        min_weight=min_weight,
        min_expected_return=min_expected_return,
        volatility_floor=volatility_floor,
        sector_constraints=sector_constraints,
        asset_metadata=asset_metadata,
        max_positions=max_positions,
        use_shrinkage=use_shrinkage,
        return_shrinkage=return_shrinkage,
    )
    weights = np.asarray(result["max_sharpe"]["weights"], dtype=float)
    metrics = {
        "expected_return": float(result["max_sharpe"]["expected_return"]),
        "expected_volatility": float(result["max_sharpe"]["expected_volatility"]),
        "sharpe_ratio": float(result["max_sharpe"]["sharpe_ratio"]),
    }
    return weights, metrics


def target_return_feasible(returns: pd.DataFrame, target_return: float, max_weight: float = 0.35, min_weight: float = 0.0) -> bool:
    """Quick feasibility check for a target return under long-only bounded weights."""
    cleaned = returns.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all").dropna(how="all").fillna(0.0)
    if cleaned.empty or cleaned.shape[1] == 0:
        return False
    annualised_returns = cleaned.mean() * 252
    max_positions = int(np.floor(1.0 / max_weight)) if max_weight > 0 else len(annualised_returns)
    best_assets = np.sort(np.asarray(annualised_returns, dtype=float))[-max(1, min(max_positions, len(annualised_returns))):]
    feasible_upper_bound = float(np.mean(best_assets)) if len(best_assets) else float(np.max(annualised_returns))
    return float(target_return) <= feasible_upper_bound + 1e-9


def optimise_portfolio(
    returns: pd.DataFrame,
    target_return: float | None = None,
    risk_free_rate: float = 0.0,
    max_weight: float = 0.35,
    min_weight: float = 0.0,
    min_expected_return: float | None = None,
    volatility_floor: float = 0.0,
    sector_constraints: dict[str, float] | None = None,
    asset_metadata: dict[str, dict[str, Any]] | None = None,
    max_volatility: float | None = None,
    max_positions: int | None = None,
    frontier_points: int = 12,
    use_shrinkage: bool = True,
    return_shrinkage: float = 0.35,
) -> dict[str, object]:
    """Optimise a portfolio for maximum Sharpe, minimum variance, and an efficient frontier with investor constraints."""
    returns = returns.replace([np.inf, -np.inf], np.nan)
    returns = returns.dropna(axis=1, how="all").dropna(how="all")
    returns = returns.fillna(0.0)
    if returns.empty or returns.shape[1] == 0:
        raise ValueError("No usable return series are available for optimisation.")
    volatility_floor = max(float(volatility_floor), 0.0)

    if min_expected_return is not None:
        min_expected_return = float(min_expected_return)

    if use_shrinkage:
        annualised_returns = shrink_expected_returns(returns.mean() * 252, shrinkage=return_shrinkage)
        covariance_matrix = estimate_shrinkage_covariance(returns)
    else:
        annualised_returns = returns.mean() * 252
        covariance_matrix = (returns.cov() * 252).to_numpy()
    n_assets = len(returns.columns)
    initial_weights = np.full(n_assets, 1 / n_assets)
    bounds = [(min_weight, max_weight) for _ in returns.columns]

    if max_positions is not None and max_weight > 0:
        min_required_positions = int(np.ceil(1.0 / max_weight))
        max_positions = max(int(max_positions), min_required_positions)

    def portfolio_stats(weights: np.ndarray) -> tuple[float, float, float]:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
        expected_return = float(weights @ annualised_returns)
        volatility = float(np.sqrt(weights @ covariance_matrix @ weights))
        sharpe_denom = max(volatility, volatility_floor)
        sharpe = (expected_return - risk_free_rate) / sharpe_denom if sharpe_denom else 0.0
        return expected_return, volatility, sharpe

    def objective(weights: np.ndarray) -> float:
        _, volatility, _ = portfolio_stats(weights)
        return volatility

    base_constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}]

    if sector_constraints:
        asset_names = list(returns.columns)
        for sector_name, max_sector_weight in sector_constraints.items():
            sector_indices = [
                index for index, ticker in enumerate(asset_names) if asset_metadata and asset_metadata.get(ticker, {}).get("sector") == sector_name
            ]
            if sector_indices:
                base_constraints.append(
                    {"type": "ineq", "fun": lambda weights, idx=sector_indices: max_sector_weight - np.sum(weights[idx])}
                )

    if max_volatility is not None:
        base_constraints.append({"type": "ineq", "fun": lambda weights: max_volatility - np.sqrt(np.asarray(weights) @ covariance_matrix @ np.asarray(weights))})

    target_constraints: list[dict[str, Any]] = []
    if target_return is not None:
        target_constraints.append({"type": "eq", "fun": lambda weights: (np.asarray(weights) @ annualised_returns) - float(target_return)})

    floor_constraint: list[dict[str, Any]] = []
    if min_expected_return is not None:
        floor_constraint.append({"type": "ineq", "fun": lambda weights: (np.asarray(weights) @ annualised_returns) - float(min_expected_return)})

    def minimise_with_constraints(objective_fn: Any, initial: np.ndarray, extra_constraints: list[dict[str, Any]] | None = None) -> np.ndarray:
        local_constraints = base_constraints + (extra_constraints or [])
        result = minimize(objective_fn, initial, method="SLSQP", bounds=bounds, constraints=local_constraints)
        weights = np.asarray(result.x, dtype=float)
        if not np.all(np.isfinite(weights)) or weights.sum() <= 0:
            return initial_weights

        if not result.success:
            weights = np.clip(weights, min_weight, max_weight)
            if weights.sum() <= 0:
                return initial_weights
            weights = weights / weights.sum()

        if max_positions is not None:
            positive_mask = weights > 1e-8
            if positive_mask.sum() > max_positions:
                top_indices = np.argsort(weights)[-max_positions:]
                reduced = np.zeros_like(weights)
                reduced[top_indices] = weights[top_indices]
                if reduced.sum() > 0:
                    weights = reduced / reduced.sum()
                else:
                    weights = initial_weights

        weights = np.asarray(weights, dtype=float)
        if weights.sum() <= 0:
            return initial_weights
        return weights / weights.sum()

    def solve_respecting_floor(objective_fn: Any) -> np.ndarray:
        # Sharpe-ratio maximisation is non-convex, so adding an inequality constraint can
        # nudge SLSQP toward a different local optimum even when that constraint is not
        # actually binding. To keep results stable across any non-binding floor value, only
        # add the floor to the solve when it would not already be satisfied naturally.
        unfloored_weights = minimise_with_constraints(objective_fn, initial_weights, extra_constraints=target_constraints)
        if not floor_constraint:
            return unfloored_weights
        unfloored_return, _, _ = portfolio_stats(unfloored_weights)
        if unfloored_return >= float(min_expected_return) - 1e-6:
            return unfloored_weights
        return minimise_with_constraints(objective_fn, initial_weights, extra_constraints=target_constraints + floor_constraint)

    min_variance_weights = solve_respecting_floor(objective)
    min_variance_return, min_variance_volatility, min_variance_sharpe = portfolio_stats(min_variance_weights)

    def sharpe_objective(weights: np.ndarray) -> float:
        _, _, sharpe = portfolio_stats(weights)
        return -sharpe

    max_sharpe_weights = solve_respecting_floor(sharpe_objective)
    max_sharpe_return, max_sharpe_volatility, max_sharpe_sharpe = portfolio_stats(max_sharpe_weights)

    # Build a genuine efficient frontier: minimum variance for a monotonically increasing
    # sequence of target returns, independent of the single headline target/floor above.
    # Solving each point directly (rather than blending two arbitrary weight vectors) and
    # sorting by achieved return guarantees the plotted line never slopes backwards.
    global_min_variance_weights = minimise_with_constraints(objective, initial_weights)
    frontier_min_return, _, _ = portfolio_stats(global_min_variance_weights)

    sorted_asset_returns = np.sort(np.asarray(annualised_returns, dtype=float))
    positions_for_upper_bound = int(np.floor(1.0 / max_weight)) if max_weight > 0 else n_assets
    positions_for_upper_bound = max(1, min(positions_for_upper_bound, n_assets))
    frontier_max_return = float(np.mean(sorted_asset_returns[-positions_for_upper_bound:]))
    if frontier_max_return <= frontier_min_return:
        frontier_max_return = frontier_min_return + max(abs(frontier_min_return), 1e-4)

    frontier_rows: list[dict[str, float]] = []
    effective_points = int(np.clip(frontier_points, 2, 30))
    for level in np.linspace(frontier_min_return, frontier_max_return, effective_points):
        level_weights = minimise_with_constraints(
            objective,
            initial_weights,
            extra_constraints=[{"type": "eq", "fun": lambda weights, target=float(level): (np.asarray(weights) @ annualised_returns) - target}],
        )
        level_return, level_volatility, level_sharpe = portfolio_stats(level_weights)
        frontier_rows.append({"target_return": level_return, "volatility": level_volatility, "sharpe": level_sharpe})

    if not frontier_rows:
        frontier_return, frontier_volatility, frontier_sharpe = portfolio_stats(initial_weights)
        frontier_rows.append({"target_return": frontier_return, "volatility": frontier_volatility, "sharpe": frontier_sharpe})

    frontier = pd.DataFrame(frontier_rows).sort_values("target_return").reset_index(drop=True)
    return {
        "max_sharpe": {
            "weights": max_sharpe_weights,
            "expected_return": max_sharpe_return,
            "expected_volatility": max_sharpe_volatility,
            "sharpe_ratio": max_sharpe_sharpe,
        },
        "min_variance": {
            "weights": min_variance_weights,
            "expected_return": min_variance_return,
            "expected_volatility": min_variance_volatility,
            "sharpe_ratio": min_variance_sharpe,
        },
        "frontier": frontier,
    }
