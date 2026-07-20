import numpy as np
import pandas as pd

from analytics.factors import compute_return_distribution_statistics, estimate_multi_factor_exposures
from analytics.optimisation import (
    align_weights_to_assets,
    build_optimal_portfolio_from_scratch,
    compute_portfolio_overlap,
    estimate_shrinkage_covariance,
    optimise_portfolio,
    shrink_expected_returns,
)
from analytics.portfolio import PortfolioAnalyticsEngine
from analytics.risk_metrics import calculate_risk_metrics
from analytics.var import compute_var_metrics
from utils.data_loader import parse_ticker_input, resolve_universe_tickers


def test_compute_return_distribution_statistics_returns_expected_keys():
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.02, 0.03, 0.01, -0.01],
            "B": [0.02, 0.00, 0.01, -0.02, 0.03],
        }
    )
    stats = compute_return_distribution_statistics(returns)
    assert set(stats.keys()) == {
        "average_daily_return",
        "average_volatility",
        "average_skewness",
        "average_kurtosis",
        "return_dispersion_across_holdings",
        "volatility_dispersion_across_holdings",
    }
    assert all(np.isfinite(value) for value in stats.values())


def test_estimate_multi_factor_exposures_recovers_known_beta():
    rng = np.random.default_rng(1)
    n_obs = 300
    market = rng.normal(0.0005, 0.01, n_obs)
    size = rng.normal(0.0002, 0.008, n_obs)
    noise = rng.normal(0.0, 0.001, n_obs)
    # Construct a portfolio with a known, exact exposure to "market" and zero exposure to "size".
    portfolio = 1.5 * market + 0.0 * size + noise
    dates = pd.date_range("2024-01-01", periods=n_obs, freq="D")
    portfolio_returns = pd.Series(portfolio, index=dates, name="portfolio")
    factor_returns = pd.DataFrame({"Market": market, "Size": size}, index=dates)

    result = estimate_multi_factor_exposures(portfolio_returns, factor_returns)
    assert abs(result["exposures"]["Market"] - 1.5) < 0.1
    assert abs(result["exposures"]["Size"]) < 0.1
    assert result["r_squared"] > 0.8
    assert result["n_observations"] == n_obs


def test_estimate_multi_factor_exposures_handles_insufficient_data():
    portfolio_returns = pd.Series([0.01, 0.02], index=pd.date_range("2024-01-01", periods=2, freq="D"))
    factor_returns = pd.DataFrame(
        {"Market": [0.01, 0.02], "Size": [0.01, 0.02], "Value": [0.01, 0.02]},
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    result = estimate_multi_factor_exposures(portfolio_returns, factor_returns)
    assert result["exposures"] == {"Market": 0.0, "Size": 0.0, "Value": 0.0}
    assert result["r_squared"] == 0.0


def test_daily_returns_are_computed():
    prices = pd.DataFrame(
        {
            "A": [100.0, 102.0, 101.0, 104.0],
            "B": [50.0, 49.0, 51.0, 52.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )
    engine = PortfolioAnalyticsEngine(prices=prices)
    returns = engine.compute_daily_returns()
    assert not returns.empty
    assert returns.shape[0] == 3


def test_risk_metrics_are_positive_and_complete():
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.02, 0.03, 0.01, -0.01],
            "B": [0.02, 0.00, 0.01, -0.02, 0.03],
        }
    )
    weights = np.array([0.6, 0.4])
    metrics = calculate_risk_metrics(returns, weights)
    assert metrics["annualized_volatility"] > 0
    assert metrics["sharpe_ratio"] >= -10
    assert "max_drawdown" in metrics


def test_var_metrics_are_non_negative():
    returns = pd.DataFrame(
        {
            "A": np.array([0.01, -0.02, 0.03, 0.01, -0.01, 0.02, -0.03, 0.04]),
            "B": np.array([0.02, 0.00, 0.01, -0.02, 0.03, -0.01, 0.02, -0.02]),
        }
    )
    weights = np.array([0.7, 0.3])
    metrics = compute_var_metrics(returns, weights, confidence=0.95)
    assert metrics["historical_var"] >= 0
    assert metrics["parametric_var"] >= 0
    assert metrics["expected_shortfall"] >= 0


def test_expected_shortfall_is_at_least_as_large_as_var():
    rng = np.random.default_rng(9)
    data = rng.normal(loc=0.0003, scale=0.015, size=(300, 3))
    returns = pd.DataFrame(data, columns=["A", "B", "C"])
    weights = np.array([0.5, 0.3, 0.2])
    metrics = compute_var_metrics(returns, weights, confidence=0.95, horizon_days=10, simulations=20000)
    assert metrics["expected_shortfall"] >= metrics["historical_var"] - 1e-9
    for level in (95, 99):
        assert metrics["expected_shortfalls"][f"expected_shortfall_{level}"] >= metrics["monte_carlo_vars"][f"monte_carlo_var_{level}"] - 1e-9


def test_evaluate_weights_reports_risk_and_concentration():
    prices = pd.DataFrame(
        {
            "A": [100.0, 102.0, 101.0, 104.0],
            "B": [50.0, 49.0, 51.0, 52.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )
    engine = PortfolioAnalyticsEngine(prices=prices)
    metrics = engine.evaluate_weights(np.array([0.6, 0.4]))
    assert metrics["expected_return"] >= 0
    assert metrics["expected_volatility"] >= 0
    assert metrics["concentration_score"] > 0


def test_short_price_history_returns_safe_metrics():
    prices = pd.DataFrame(
        {"A": [100.0], "B": [50.0]},
        index=pd.date_range("2024-01-01", periods=1, freq="D"),
    )
    engine = PortfolioAnalyticsEngine(prices=prices)
    summary = engine.build_overview_metrics()
    assert summary["daily_pnl"] == 0.0
    assert summary["weekly_pnl"] == 0.0
    assert summary["annual_return"] == 0.0
    assert summary["total_return"] == 0.0


def test_parse_ticker_input_supports_multiple_separators():
    parsed = parse_ticker_input("AAPL, MSFT\nAMZN   GOOGL")
    assert parsed == ["AAPL", "MSFT", "AMZN", "GOOGL"]


def test_parse_ticker_input_deduplicates_and_strips_trailing_punctuation():
    parsed = parse_ticker_input("AAPL,MSFT,AAPL,ANTO.L.,GOOG;")
    assert parsed == ["AAPL", "MSFT", "ANTO.L", "GOOG"]


def test_resolve_universe_tickers_falls_back_to_portfolio_when_empty():
    assert resolve_universe_tickers(["AAPL", "MSFT"], []) == ["AAPL", "MSFT"]
    assert resolve_universe_tickers(["AAPL", "MSFT"], ["AMZN", "GOOGL"]) == ["AMZN", "GOOGL"]


def test_data_quality_summary_flags_problematic_tickers():
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0],
            "B": [50.0, np.nan, np.nan, 53.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )
    engine = PortfolioAnalyticsEngine(prices=prices)
    summary = engine.get_data_quality_summary()
    assert "A" in summary
    assert "B" in summary
    assert summary["B"]["status"] == "warning"


def test_evaluate_weights_rejects_invalid_inputs():
    prices = pd.DataFrame(
        {
            "A": [100.0, 102.0, 101.0, 104.0],
            "B": [50.0, 49.0, 51.0, 52.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )
    engine = PortfolioAnalyticsEngine(prices=prices)
    try:
        engine.evaluate_weights(np.array([0.0, 0.0]))
    except ValueError as exc:
        assert "positive" in str(exc).lower()
    else:
        raise AssertionError("Expected invalid weights to raise a ValueError")


def test_frontier_generation_returns_rows_for_plotting():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, -0.008, 0.028, 0.012],
            "C": [0.008, 0.015, -0.004, 0.017, 0.01],
        }
    )
    result = optimise_portfolio(returns, target_return=0.12)
    frontier = result["frontier"]
    assert not frontier.empty
    assert {"target_return", "volatility", "sharpe"}.issubset(frontier.columns)


def test_frontier_target_return_is_monotonically_non_decreasing():
    rng = np.random.default_rng(7)
    n_obs, n_assets = 60, 8
    data = rng.normal(loc=0.0005, scale=0.01, size=(n_obs, n_assets))
    returns = pd.DataFrame(data, columns=[f"A{i}" for i in range(n_assets)])
    result = optimise_portfolio(returns, target_return=0.20, min_expected_return=0.15, max_weight=1.0, min_weight=0.0)
    frontier_returns = result["frontier"]["target_return"].to_numpy()
    assert len(frontier_returns) >= 2
    assert np.all(np.diff(frontier_returns) >= -1e-9)


def test_build_optimal_portfolio_from_scratch_returns_full_allocation():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, -0.008, 0.028, 0.012],
            "C": [0.008, 0.015, -0.004, 0.017, 0.01],
        }
    )
    weights, _ = build_optimal_portfolio_from_scratch(returns)
    assert weights.shape[0] == returns.shape[1]
    assert abs(weights.sum() - 1.0) < 1e-6
    assert np.all(weights >= 0)


def test_optimisation_supports_target_and_sector_constraints():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, -0.008, 0.028, 0.012],
            "C": [0.008, 0.015, -0.004, 0.017, 0.01],
        }
    )
    asset_metadata = {
        "A": {"sector": "Technology"},
        "B": {"sector": "Technology"},
        "C": {"sector": "Healthcare"},
    }
    result = optimise_portfolio(
        returns,
        target_return=0.12,
        max_weight=0.60,
        min_weight=0.05,
        sector_constraints={"Technology": 0.70},
        asset_metadata=asset_metadata,
    )
    weights = result["max_sharpe"]["weights"]
    assert abs(weights.sum() - 1.0) < 1e-6
    assert weights.min() >= 0.05
    assert weights.max() <= 0.6000001


def test_optimisation_hits_requested_target_when_feasible():
    returns = pd.DataFrame(
        {
            "A": [0.015, 0.014, 0.016, 0.015, 0.014],
            "B": [0.010, 0.011, 0.009, 0.010, 0.011],
            "C": [0.008, 0.007, 0.009, 0.008, 0.007],
        }
    )
    target_return = 0.015
    result = optimise_portfolio(returns, target_return=target_return, max_weight=1.0, min_weight=0.0)
    achieved = result["max_sharpe"]["expected_return"]
    assert achieved >= target_return - 1e-3


def test_optimisation_respects_volatility_cap():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, -0.008, 0.028, 0.012],
            "C": [0.008, 0.015, -0.004, 0.017, 0.01],
        }
    )
    result = optimise_portfolio(returns, target_return=0.10, max_volatility=0.20)
    weights = result["max_sharpe"]["weights"]
    annualised_returns = returns.mean() * 252
    covariance = returns.cov() * 252
    volatility = float(np.sqrt(weights @ covariance.to_numpy() @ weights))
    assert volatility <= 0.20 + 1e-9
    assert abs(weights.sum() - 1.0) < 1e-6


def test_align_weights_to_assets_uses_matching_weights_or_fallback():
    aligned = align_weights_to_assets(np.array([0.2, 0.8]), ["A", "B"])
    assert np.allclose(aligned, np.array([0.2, 0.8]))

    fallback = align_weights_to_assets(np.array([0.3, 0.2, 0.5]), ["A", "B"], fallback_weights=np.array([0.6, 0.4]))
    assert np.allclose(fallback, np.array([0.6, 0.4]))

    equal_weight = align_weights_to_assets(np.array([0.3, 0.2, 0.5]), ["A", "B"])
    assert np.allclose(equal_weight, np.array([0.5, 0.5]))


def test_optimal_portfolio_can_limit_number_of_positions():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, -0.008, 0.028, 0.012],
            "C": [0.008, 0.015, -0.004, 0.017, 0.01],
            "D": [0.009, 0.016, -0.005, 0.018, 0.011],
        }
    )
    weights, _ = build_optimal_portfolio_from_scratch(returns, max_positions=2)
    assert np.count_nonzero(weights > 1e-8) <= int(np.ceil(1.0 / 0.35))
    assert abs(weights.sum() - 1.0) < 1e-6


def test_max_positions_keeps_relative_weights_not_forced_equal():
    returns = pd.DataFrame(
        {
            "A": [0.05, 0.04, 0.06, 0.05, 0.04, 0.06],
            "B": [0.03, 0.02, 0.04, 0.03, 0.02, 0.04],
            "C": [0.01, 0.00, 0.02, 0.01, 0.00, 0.02],
            "D": [-0.01, -0.02, 0.00, -0.01, -0.02, 0.00],
        }
    )
    result = optimise_portfolio(returns, target_return=None, max_weight=0.70, min_weight=0.00, max_positions=2)
    weights = np.asarray(result["max_sharpe"]["weights"], dtype=float)
    selected = weights[weights > 1e-8]
    assert selected.shape[0] <= 2
    if selected.shape[0] == 2:
        assert not np.isclose(selected[0], selected[1])


def test_optimisation_handles_partial_nan_returns_without_nan_metrics():
    returns = pd.DataFrame(
        {
            "A": [0.01, np.nan, -0.01, 0.03, 0.01],
            "B": [0.012, 0.018, np.nan, 0.028, 0.012],
            "C": [np.nan, 0.015, -0.004, 0.017, 0.01],
        }
    )
    result = optimise_portfolio(returns, target_return=0.10)
    assert np.isfinite(result["max_sharpe"]["expected_return"])
    assert np.isfinite(result["max_sharpe"]["expected_volatility"])
    assert np.isfinite(result["max_sharpe"]["sharpe_ratio"])


def test_optimisation_respects_min_expected_return_floor():
    returns = pd.DataFrame(
        {
            "A": [0.002, 0.003, 0.001, 0.0025, 0.002],
            "B": [0.0002, 0.0003, 0.0001, 0.0002, 0.00025],
        }
    )
    result = optimise_portfolio(
        returns,
        target_return=None,
        max_weight=1.0,
        min_weight=0.0,
        min_expected_return=0.40,
    )
    assert result["max_sharpe"]["expected_return"] >= 0.40 - 1e-6


def test_min_expected_return_floor_is_a_minimum_not_an_exact_target():
    # A floor that is already comfortably satisfied by the best-Sharpe portfolio must not
    # pin the optimiser to the floor value; it should only bind when actually necessary.
    returns = pd.DataFrame(
        {
            "A": [0.02, 0.018, 0.022, 0.019, 0.021],
            "B": [0.001, -0.001, 0.0015, -0.0005, 0.0008],
        }
    )
    unconstrained = optimise_portfolio(returns, target_return=None, max_weight=1.0, min_weight=0.0, use_shrinkage=False)
    with_floor = optimise_portfolio(returns, target_return=None, min_expected_return=0.05, max_weight=1.0, min_weight=0.0, use_shrinkage=False)
    assert abs(with_floor["max_sharpe"]["expected_return"] - unconstrained["max_sharpe"]["expected_return"]) < 1e-3


def test_different_non_binding_floors_give_identical_results():
    # Two different floor values that are both below the natural Sharpe optimum's return
    # must not perturb the solver into different local optima or different volatility.
    rng = np.random.default_rng(11)
    n_obs, n_assets = 40, 10
    data = rng.normal(loc=0.0008, scale=0.012, size=(n_obs, n_assets))
    returns = pd.DataFrame(data, columns=[f"A{i}" for i in range(n_assets)])
    low_floor = optimise_portfolio(returns, target_return=None, min_expected_return=0.05, max_weight=1.0, min_weight=0.0)
    high_floor = optimise_portfolio(returns, target_return=None, min_expected_return=0.10, max_weight=1.0, min_weight=0.0)
    assert low_floor["max_sharpe"]["expected_return"] > 0.10
    assert high_floor["max_sharpe"]["expected_return"] > 0.10
    assert abs(low_floor["max_sharpe"]["expected_volatility"] - high_floor["max_sharpe"]["expected_volatility"]) < 1e-6
    assert np.allclose(low_floor["max_sharpe"]["weights"], high_floor["max_sharpe"]["weights"], atol=1e-6)


def test_volatility_floor_limits_sharpe_in_low_vol_regime():
    returns = pd.DataFrame(
        {
            "A": [0.001, 0.0012, 0.0011, 0.0009, 0.001],
            "B": [0.001, 0.0011, 0.00105, 0.00095, 0.001],
        }
    )
    no_floor = optimise_portfolio(returns, target_return=None, max_weight=1.0, min_weight=0.0, volatility_floor=0.0)
    with_floor = optimise_portfolio(returns, target_return=None, max_weight=1.0, min_weight=0.0, volatility_floor=0.10)
    assert with_floor["max_sharpe"]["sharpe_ratio"] <= no_floor["max_sharpe"]["sharpe_ratio"]


def test_shrink_expected_returns_pulls_estimates_toward_grand_mean():
    raw = pd.Series({"A": 0.40, "B": -0.20, "C": 0.10})
    shrunk = shrink_expected_returns(raw, shrinkage=0.5)
    grand_mean = raw.mean()
    assert (shrunk - grand_mean).abs().sum() < (raw - grand_mean).abs().sum()
    # Full shrinkage collapses every estimate onto the grand mean.
    fully_shrunk = shrink_expected_returns(raw, shrinkage=1.0)
    assert np.allclose(fully_shrunk.to_numpy(), grand_mean)
    # No shrinkage returns the original estimates unchanged.
    unshrunk = shrink_expected_returns(raw, shrinkage=0.0)
    assert np.allclose(unshrunk.to_numpy(), raw.to_numpy())


def test_shrinkage_covariance_is_better_conditioned_than_sample_covariance():
    rng = np.random.default_rng(42)
    n_obs, n_assets = 30, 25
    data = rng.normal(scale=0.01, size=(n_obs, n_assets))
    returns = pd.DataFrame(data, columns=[f"A{i}" for i in range(n_assets)])
    sample_cov = returns.cov().to_numpy() * 252
    shrunk_cov = estimate_shrinkage_covariance(returns)
    sample_condition = np.linalg.cond(sample_cov)
    shrunk_condition = np.linalg.cond(shrunk_cov)
    assert shrunk_condition < sample_condition


def test_compute_portfolio_overlap_reports_matching_tickers():
    summary = compute_portfolio_overlap(["AAPL", "MSFT", "GOOG"], ["MSFT", "GOOG", "AMZN"])
    assert summary["overlap_count"] == 2
    assert summary["overlap_tickers"] == ["GOOG", "MSFT"]
    assert summary["builder_count"] == 3
    assert summary["current_count"] == 3
    assert abs(summary["overlap_ratio"] - (2 / 3)) < 1e-9
