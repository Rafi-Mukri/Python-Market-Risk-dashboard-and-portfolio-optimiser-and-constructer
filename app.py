from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.correlations import compute_correlation_analysis
from analytics.factors import compute_return_distribution_statistics, estimate_multi_factor_exposures
from analytics.optimisation import align_weights_to_assets, build_optimal_portfolio_from_scratch, compute_portfolio_overlap, optimise_portfolio
from analytics.portfolio import PortfolioAnalyticsEngine
from analytics.risk_metrics import calculate_risk_metrics
from analytics.stress_testing import DEFAULT_SCENARIOS, project_scenario_loss
from analytics.var import compute_var_metrics
from config import configure_page, project_title
from utils.data_loader import PRESET_TICKERS, get_current_engine, load_factor_returns, load_portfolio_data, parse_ticker_input, resolve_universe_tickers


st.set_page_config(page_title=project_title, page_icon="📈", layout="wide")
configure_page()


def render_metric_card(title: str, value: str, explanation: str, tone: str = "info") -> None:
    tone_styles = {
        "info": ("#6ec5ff", "rgba(110, 197, 255, 0.16)"),
        "success": ("#55d98c", "rgba(85, 217, 140, 0.16)"),
        "warning": ("#f7c948", "rgba(247, 201, 72, 0.16)"),
        "danger": ("#ff6b6b", "rgba(255, 107, 107, 0.16)"),
    }
    accent, background = tone_styles.get(tone, tone_styles["info"])
    st.markdown(
        f"""
        <div class="info-card" style="border-color:{accent}; background:{background};">
            <div style="color:{accent}; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em;">{title}</div>
            <div style="font-size:1.35rem; font-weight:700; margin-top:0.35rem;">{value}</div>
            <div style="font-size:0.84rem; color:#dce7ff; margin-top:0.4rem;">{explanation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_active_engine(base_engine: PortfolioAnalyticsEngine, weights: np.ndarray, epsilon: float = 1e-6) -> PortfolioAnalyticsEngine:
    """Build a display engine that drops zero-weight tickers and renormalises the remainder."""
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.full(len(weights), 1 / len(weights))
    else:
        weights = weights / weights.sum()
    keep_mask = weights > epsilon
    if not np.any(keep_mask):
        keep_mask = np.ones_like(weights, dtype=bool)
    kept_tickers = [ticker for ticker, keep in zip(base_engine.prices.columns, keep_mask) if keep]
    kept_weights = weights[keep_mask]
    kept_weights = kept_weights / kept_weights.sum()
    return PortfolioAnalyticsEngine(
        prices=base_engine.prices.loc[:, kept_tickers],
        weights=kept_weights,
        benchmark=base_engine.benchmark,
        benchmark_prices=base_engine.benchmark_prices,
        asset_metadata=base_engine.asset_metadata,
    )


def drop_zero_weight_entries(names: list[str], weights: np.ndarray, epsilon: float = 1e-6) -> tuple[list[str], np.ndarray]:
    """Filter out near-zero weight entries from a (names, weights) pair for display purposes."""
    weights = np.asarray(weights, dtype=float)
    keep_mask = weights > epsilon
    if not np.any(keep_mask):
        return list(names), weights
    return [name for name, keep in zip(names, keep_mask) if keep], weights[keep_mask]



with st.sidebar:
    st.header("Portfolio setup")
    uploaded_file = st.file_uploader("Upload portfolio CSV", type=["csv"])
    portfolio_mode = st.radio("Weighting", ["Equal Weighted", "Custom Weighted"], horizontal=True)
    benchmark_ticker = st.text_input("Benchmark ticker", value="SPY")
    portfolio_value = st.number_input(
        "Portfolio value (£)",
        min_value=0.0,
        value=10000.0,
        step=100.0,
        key="portfolio_value_input",
        help="Your actual total portfolio value. Used to convert percentage-based metrics (P&L, VaR, Expected Shortfall) into £ amounts.",
    )

    st.subheader("Current portfolio")
    raw_tickers = st.text_area("Portfolio tickers", value=st.session_state.get("raw_portfolio_tickers", "AAPL\nMSFT\nAMZN\nGOOGL"), height=100)
    raw_weights = st.text_input("Portfolio weights (optional)", value="")
    if st.button("Refresh portfolio", use_container_width=True):
        tickers = parse_ticker_input(raw_tickers)
        weights = None
        if portfolio_mode == "Custom Weighted" and raw_weights.strip():
            weights = [float(item.strip()) for item in raw_weights.split(",") if item.strip()]
        engine = load_portfolio_data(uploaded_file=uploaded_file, tickers=tickers, weights=weights, benchmark_ticker=benchmark_ticker)
        st.session_state["portfolio_engine"] = engine
        st.session_state["raw_portfolio_tickers"] = raw_tickers
        st.success("Portfolio refreshed")

    st.markdown("---")
    st.subheader("Optimisation universe")
    preset_choice = st.selectbox("Preset universe", options=list(PRESET_TICKERS.keys()), index=0)
    if st.button("Load preset universe", use_container_width=True):
        preset_tickers = PRESET_TICKERS[preset_choice]
        st.session_state["raw_optimisation_tickers"] = "\n".join(preset_tickers)
    optimisation_tickers_text = st.text_area(
        "Universe for building from scratch",
        value=st.session_state.get("raw_optimisation_tickers", "\n".join(PRESET_TICKERS["All"])),
        height=120,
    )
    optimisation_tickers = parse_ticker_input(optimisation_tickers_text)
    if optimisation_tickers:
        st.caption(f"Optimiser universe contains {len(optimisation_tickers)} tickers.")
    else:
        st.caption("Optimiser universe is empty; the builder will use the current portfolio tickers instead.")

    st.markdown("---")
    st.caption("Live data is sourced from Yahoo Finance.")


engine = get_current_engine()

# Resolve the optimisation universe and run the core optimiser solves early so their results
# can determine which portfolio drives every metric in the app (not just the Optimisation
# tab). Widget values are read via matching session_state keys so this stays in sync with the
# controls rendered later inside the Optimisation tab, within the same script run (Streamlit
# resolves widget state from session_state at the start of every run, before this code runs).
optimisation_ticker_set = resolve_universe_tickers(list(engine.prices.columns), optimisation_tickers)
optimisation_universe_error: str | None = None
if optimisation_ticker_set != list(engine.prices.columns):
    try:
        optimisation_engine = load_portfolio_data(tickers=optimisation_ticker_set, benchmark_ticker=benchmark_ticker)
    except Exception as exc:
        optimisation_universe_error = str(exc)
        optimisation_engine = engine
else:
    optimisation_engine = engine

_default_scratch_max_positions = min(25, max(1, len(optimisation_engine.prices.columns)))
min_expected_return_floor = st.session_state.get("opt_min_expected_return_floor", 0.06)
volatility_sanity_floor = st.session_state.get("opt_volatility_floor", 0.05)
use_shrinkage_estimates = st.session_state.get("opt_use_shrinkage", True)
scratch_max_positions = st.session_state.get("opt_scratch_max_positions", _default_scratch_max_positions)
active_sector_constraints: dict[str, float] = {}

active_engine = engine
try:
    base_optimisation = optimise_portfolio(
        optimisation_engine.returns,
        target_return=None,
        max_weight=0.35,
        min_weight=0.00,
        sector_constraints={},
        asset_metadata=optimisation_engine.asset_metadata,
    )
    suggested_target_return = float(np.clip(float(base_optimisation["max_sharpe"]["expected_return"]), -0.50, 1.00))

    optimisation_result = optimise_portfolio(
        optimisation_engine.returns,
        target_return=None,
        max_weight=1.0,
        min_weight=0.0,
        min_expected_return=min_expected_return_floor,
        volatility_floor=volatility_sanity_floor,
        sector_constraints=active_sector_constraints,
        asset_metadata=optimisation_engine.asset_metadata,
        use_shrinkage=use_shrinkage_estimates,
    )
    current_portfolio_result = optimise_portfolio(
        engine.returns,
        target_return=None,
        max_weight=1.0,
        min_weight=0.0,
        min_expected_return=min_expected_return_floor,
        volatility_floor=volatility_sanity_floor,
        sector_constraints=active_sector_constraints,
        asset_metadata=engine.asset_metadata,
        use_shrinkage=use_shrinkage_estimates,
    )
    max_sharpe = optimisation_result["max_sharpe"]
    current_portfolio_max_sharpe = current_portfolio_result["max_sharpe"]
    min_variance = optimisation_result["min_variance"]
    frontier = optimisation_result["frontier"]

    current_portfolio_natural = optimise_portfolio(
        engine.returns,
        target_return=None,
        max_weight=1.0,
        min_weight=0.0,
        sector_constraints={},
        asset_metadata=engine.asset_metadata,
        use_shrinkage=use_shrinkage_estimates,
    )
    current_portfolio_natural_return = float(current_portfolio_natural["max_sharpe"]["expected_return"])

    scratch_weights, scratch_metrics = build_optimal_portfolio_from_scratch(
        optimisation_engine.returns,
        target_return=None,
        max_weight=1.0,
        min_weight=0.0,
        min_expected_return=min_expected_return_floor,
        volatility_floor=volatility_sanity_floor,
        sector_constraints=active_sector_constraints,
        asset_metadata=optimisation_engine.asset_metadata,
        max_positions=int(scratch_max_positions),
        use_shrinkage=use_shrinkage_estimates,
    )

    # Builder mode determines which portfolio drives every metric and chart in the app.
    builder_mode = st.session_state.get("builder_mode_radio", "Manual weights")
    if builder_mode == "Use current weights":
        default_weights = engine.weights
        builder_engine = engine
    elif builder_mode == "Use optimised weights":
        default_weights = align_weights_to_assets(
            current_portfolio_max_sharpe["weights"],
            list(engine.prices.columns),
            fallback_weights=np.full(len(engine.prices.columns), 1 / len(engine.prices.columns)),
        )
        builder_engine = engine
    elif builder_mode == "Build from scratch":
        default_weights = align_weights_to_assets(
            scratch_weights,
            list(optimisation_engine.prices.columns),
            fallback_weights=np.full(len(optimisation_engine.prices.columns), 1 / len(optimisation_engine.prices.columns)),
        )
        builder_engine = optimisation_engine
    else:
        default_weights = np.full(len(engine.prices.columns), 1 / len(engine.prices.columns))
        builder_engine = engine

    # The text box's key includes every setting that can change the suggested weights, so it
    # automatically refreshes to a fresh optimiser suggestion whenever the floor, volatility
    # floor, shrinkage toggle, scratch position cap, or mode changes. Typing custom weights is
    # still preserved as long as none of those settings change afterward.
    builder_weights_key = (
        f"builder_weights_text_input_{builder_mode}_{min_expected_return_floor}_{volatility_sanity_floor}_"
        f"{use_shrinkage_estimates}_{scratch_max_positions}"
    )
    default_builder_weights_text = ", ".join(f"{value:.3f}" for value in default_weights)
    builder_weights_text = st.session_state.get(builder_weights_key, default_builder_weights_text)
    try:
        builder_weights = np.array([float(item.strip()) for item in builder_weights_text.split(",") if item.strip()], dtype=float)
        if len(builder_weights) != len(builder_engine.prices.columns):
            builder_weights = np.asarray(default_weights, dtype=float)
    except ValueError:
        builder_weights = np.asarray(default_weights, dtype=float)
    if len(builder_weights) != len(builder_engine.prices.columns) or builder_weights.sum() <= 0:
        builder_weights = np.full(len(builder_engine.prices.columns), 1 / len(builder_engine.prices.columns))

    active_engine = build_active_engine(builder_engine, builder_weights)
except Exception:
    active_engine = engine

summary = active_engine.build_overview_metrics()
get_data_quality = getattr(active_engine, "get_data_quality_summary", None)
data_quality = get_data_quality() if callable(get_data_quality) else {}

st.markdown(
    """
    <div class="hero-card">
        <h2 style="margin-bottom:0.25rem;">Personal Market Risk Workspace</h2>
        <p style="margin:0.2rem 0 0; color:#dce7ff;">A professional, single-screen dashboard for monitoring portfolio performance, risk, stress, optimisation, and holding-level diagnostics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(f"All metrics and charts below reflect the '{builder_mode}' builder selection (zero-weight tickers are hidden). Change this in the Optimisation tab's Portfolio builder section.")

summary_cols = st.columns(6)
_daily_return = float(active_engine.portfolio_returns.iloc[-1]) if not active_engine.portfolio_returns.empty else 0.0
_weekly_return = float(active_engine.portfolio_returns.tail(min(5, len(active_engine.portfolio_returns))).sum()) if not active_engine.portfolio_returns.empty else 0.0
with summary_cols[0]:
    render_metric_card("Portfolio Value", f"£{portfolio_value:,.2f}", "Your entered portfolio value (set in the sidebar)", "info")
with summary_cols[1]:
    render_metric_card("Daily P&L", f"£{portfolio_value * _daily_return:,.2f} ({_daily_return:+.2%})", "Recent daily move", "info")
with summary_cols[2]:
    render_metric_card("Weekly P&L", f"£{portfolio_value * _weekly_return:,.2f} ({_weekly_return:+.2%})", "Recent weekly move", "info")
with summary_cols[3]:
    render_metric_card("Annual Return", f"{summary['annual_return']:.2%}", "Annualized return estimate", "success")
with summary_cols[4]:
    render_metric_card("Total Return", f"{summary['total_return']:.2%}", "Cumulative return", "success")
with summary_cols[5]:
    render_metric_card("Holdings", f"{summary['number_of_holdings']}", "Number of active (nonzero-weight) positions", "info")

risk_summary = calculate_risk_metrics(active_engine.returns, active_engine.weights, active_engine.benchmark_returns)
health_tone = "success" if risk_summary["sharpe_ratio"] > 0 else "warning"
health_message = "Portfolio is carrying positive risk-adjusted performance." if risk_summary["sharpe_ratio"] > 0 else "Portfolio is under pressure; review allocation and risk exposure."
problematic_tickers = [ticker for ticker, info in data_quality.items() if info["status"] == "warning"]
if problematic_tickers:
    st.markdown(
        f"<div class='info-card' style='margin-top:0.6rem; margin-bottom:0.6rem; border-color:#f7c948; background:rgba(247, 201, 72, 0.16);'>"
        f"<strong>Data quality warning:</strong> the following tickers have missing or sparse price history: {', '.join(problematic_tickers)}.</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="info-card" style="margin-top:0.6rem; margin-bottom:1rem; border-color:{'#55d98c' if health_tone == 'success' else '#f7c948'}; background:rgba(255,255,255,0.06);">
        <strong>Portfolio health:</strong> {health_message}
        <br />Current volatility is {risk_summary['annualized_volatility']:.2%} and max drawdown is {risk_summary['max_drawdown']:.2%}.
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, risk_tab, var_tab, stress_tab, correlation_tab, performance_tab, factors_tab, holdings_tab, optimisation_tab = st.tabs(
    ["Overview", "Risk Metrics", "VaR", "Stress Testing", "Correlation", "Performance", "Factors", "Holdings", "Optimisation"]
)

with overview_tab:
    st.subheader("Portfolio overview")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(active_engine.plot_portfolio_value(), use_container_width=True)
    with col2:
        st.plotly_chart(active_engine.plot_cumulative_return(), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(active_engine.plot_daily_returns(), use_container_width=True)
    with col4:
        st.plotly_chart(active_engine.plot_asset_allocation(), use_container_width=True)

    col5, col6 = st.columns(2)
    with col5:
        st.plotly_chart(active_engine.plot_sector_allocation(), use_container_width=True)
    with col6:
        st.plotly_chart(active_engine.plot_country_allocation(), use_container_width=True)

    st.caption(f"Largest holding: {summary['largest_holding']} | Cash allocation: {summary['cash_allocation']:.2%}")

with risk_tab:
    st.subheader("Risk metrics")
    risk_metrics = calculate_risk_metrics(active_engine.returns, active_engine.weights, active_engine.benchmark_returns)
    metric_definitions = [
        ("Annualised Volatility", risk_metrics["annualized_volatility"], "Portfolio volatility on an annualised basis", "danger"),
        ("Beta", risk_metrics["beta"], "Sensitivity to benchmark movements", "info"),
        ("Sharpe Ratio", risk_metrics["sharpe_ratio"], "Risk-adjusted excess return", "success"),
        ("Sortino Ratio", risk_metrics["sortino_ratio"], "Return per unit of downside risk", "success"),
        ("Treynor Ratio", risk_metrics["treynor_ratio"], "Excess return per unit of beta", "info"),
        ("Information Ratio", risk_metrics["information_ratio"], "Active return per unit of tracking error", "info"),
        ("Tracking Error", risk_metrics["tracking_error"], "Active risk versus benchmark", "warning"),
        ("Maximum Drawdown", risk_metrics["max_drawdown"], "Largest peak-to-trough decline", "danger"),
        ("Downside Deviation", risk_metrics["downside_deviation"], "Negative-return volatility only", "warning"),
        ("Skewness", risk_metrics["skewness"], "Shape of the return distribution", "info"),
        ("Kurtosis", risk_metrics["kurtosis"], "Tail-risk concentration", "info"),
    ]
    metric_columns = st.columns(3)
    for index, (name, value, explanation, tone) in enumerate(metric_definitions):
        with metric_columns[index % 3]:
            render_metric_card(name, f"{value:.3f}", explanation, tone)

    rolling_volatility = active_engine.portfolio_returns.rolling(60).std() * np.sqrt(252)
    rolling_sharpe = active_engine.portfolio_returns.rolling(60).mean() / rolling_volatility.replace(0, np.nan)
    trend_frame = pd.DataFrame({"Rolling Volatility": rolling_volatility, "Rolling Sharpe": rolling_sharpe}).dropna()
    st.plotly_chart(px.line(trend_frame, title="Rolling Risk Trend"), use_container_width=True)

with var_tab:
    st.subheader("Value at Risk")
    st.caption("All figures below are positive percentages representing potential loss, converted to £ using your portfolio value from the sidebar.")
    horizon_days = st.slider("Horizon (days)", 5, 30, 10)
    confidence = 0.95
    var_metrics = compute_var_metrics(active_engine.returns, active_engine.weights, confidence=confidence, horizon_days=horizon_days, simulations=20000)

    var_cols = st.columns(3)
    with var_cols[0]:
        render_metric_card(
            "Historical VaR 95%",
            f"{var_metrics['historical_vars']['historical_var_95']:.2%}",
            f"£{portfolio_value * var_metrics['historical_vars']['historical_var_95']:,.2f} potential loss over {horizon_days}d",
            "danger",
        )
    with var_cols[1]:
        render_metric_card(
            "Monte Carlo VaR 95%",
            f"{var_metrics['monte_carlo_vars']['monte_carlo_var_95']:.2%}",
            f"£{portfolio_value * var_metrics['monte_carlo_vars']['monte_carlo_var_95']:,.2f} potential loss over {horizon_days}d",
            "warning",
        )
    with var_cols[2]:
        render_metric_card(
            "Expected Shortfall 95%",
            f"{var_metrics['expected_shortfalls']['expected_shortfall_95']:.2%}",
            f"£{portfolio_value * var_metrics['expected_shortfalls']['expected_shortfall_95']:,.2f} average loss beyond VaR",
            "danger",
        )

    st.dataframe(
        pd.DataFrame(
            {
                "Metric": ["Historical VaR", "Parametric VaR", "Monte Carlo VaR", "Expected Shortfall"],
                "95%": [
                    var_metrics["historical_vars"]["historical_var_95"],
                    var_metrics["parametric_vars"]["parametric_var_95"],
                    var_metrics["monte_carlo_vars"]["monte_carlo_var_95"],
                    var_metrics["expected_shortfalls"]["expected_shortfall_95"],
                ],
                "99%": [
                    var_metrics["historical_vars"].get("historical_var_99", 0.0),
                    var_metrics["parametric_vars"].get("parametric_var_99", 0.0),
                    var_metrics["monte_carlo_vars"].get("monte_carlo_var_99", 0.0),
                    var_metrics["expected_shortfalls"].get("expected_shortfall_99", 0.0),
                ],
                "95% (£)": [
                    portfolio_value * var_metrics["historical_vars"]["historical_var_95"],
                    portfolio_value * var_metrics["parametric_vars"]["parametric_var_95"],
                    portfolio_value * var_metrics["monte_carlo_vars"]["monte_carlo_var_95"],
                    portfolio_value * var_metrics["expected_shortfalls"]["expected_shortfall_95"],
                ],
                "99% (£)": [
                    portfolio_value * var_metrics["historical_vars"].get("historical_var_99", 0.0),
                    portfolio_value * var_metrics["parametric_vars"].get("parametric_var_99", 0.0),
                    portfolio_value * var_metrics["monte_carlo_vars"].get("monte_carlo_var_99", 0.0),
                    portfolio_value * var_metrics["expected_shortfalls"].get("expected_shortfall_99", 0.0),
                ],
            }
        ).style.format({"95%": "{:.2%}", "99%": "{:.2%}", "95% (£)": "£{:,.2f}", "99% (£)": "£{:,.2f}"})
    )

    loss_series = pd.Series(var_metrics["simulated_losses"] * portfolio_value, name="Simulated Loss (£)")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.histogram(loss_series, nbins=60, title="Loss Distribution (£)"), use_container_width=True)
    with col2:
        ci_frame = pd.DataFrame(
            {
                "Confidence Level": ["95%", "99%"],
                "Lower Bound (£)": [
                    portfolio_value * var_metrics["confidence_intervals"]["ci_95"][0],
                    portfolio_value * var_metrics["confidence_intervals"]["ci_99"][0],
                ],
                "Upper Bound (£)": [
                    portfolio_value * var_metrics["confidence_intervals"]["ci_95"][1],
                    portfolio_value * var_metrics["confidence_intervals"]["ci_99"][1],
                ],
            }
        )
        st.plotly_chart(px.bar(ci_frame, x="Confidence Level", y=["Lower Bound (£)", "Upper Bound (£)"], barmode="group", title="VaR Confidence Intervals (£)"), use_container_width=True)

with stress_tab:
    st.subheader("Stress testing")
    base_return = float(active_engine.portfolio_returns.mean())
    scenario_bank: dict[str, float] = dict(DEFAULT_SCENARIOS)
    if "custom_scenarios" in st.session_state:
        scenario_bank.update(st.session_state["custom_scenarios"])

    scenario_table = []
    for name, shock in scenario_bank.items():
        scenario_table.append({"Scenario": name, "Shock": f"{shock:+.2%}", "Projected Loss": f"{project_scenario_loss(base_return, shock):.2%}"})
    st.dataframe(pd.DataFrame(scenario_table))

    with st.expander("Add a custom scenario"):
        scenario_name = st.text_input("Scenario name")
        scenario_shock = st.number_input("Shock (decimal)", value=-0.05, format="%.4f")
        if st.button("Save scenario"):
            if scenario_name:
                st.session_state.setdefault("custom_scenarios", {})[scenario_name] = float(scenario_shock)
                st.success("Scenario saved")

with correlation_tab:
    st.subheader("Correlation and covariance")
    analysis = compute_correlation_analysis(active_engine.returns, active_engine.benchmark_returns)
    corr = analysis["correlation_matrix"].round(3)
    cov = analysis["covariance_matrix"].round(6)
    st.dataframe(corr)
    st.plotly_chart(px.imshow(corr, title="Correlation Heatmap"), use_container_width=True)
    st.dataframe(cov)
    if active_engine.benchmark_returns is not None:
        st.plotly_chart(px.line(active_engine.returns.apply(lambda column: column.rolling(60).corr(active_engine.benchmark_returns)).dropna(), title="Rolling Correlation with Benchmark"), use_container_width=True)
    contribution_frame = pd.DataFrame(
        {
            "Holding": active_engine.prices.columns,
            "Weight": active_engine.weights,
            "Contribution to Risk": [active_engine.get_holding_metrics(ticker)["contribution_to_portfolio_risk"] for ticker in active_engine.prices.columns],
        }
    ).sort_values("Contribution to Risk", ascending=False)
    st.dataframe(contribution_frame)
    st.metric("Diversification Score", f"{analysis['diversification_score']:.3f}")

with performance_tab:
    st.subheader("Performance analytics")
    rolling_return = active_engine.portfolio_returns.rolling(30).mean()
    rolling_volatility = active_engine.portfolio_returns.rolling(30).std() * np.sqrt(252)
    rolling_sharpe = rolling_return / rolling_volatility.replace(0, np.nan)
    performance_frame = pd.DataFrame({"Rolling Return": rolling_return, "Rolling Volatility": rolling_volatility, "Rolling Sharpe": rolling_sharpe}).dropna()
    st.plotly_chart(px.line(performance_frame, title="Rolling Performance"), use_container_width=True)

    if active_engine.benchmark_returns is not None:
        beta_series = active_engine.portfolio_returns.rolling(60).cov(active_engine.benchmark_returns).div(active_engine.benchmark_returns.rolling(60).var().replace(0, np.nan))
        alpha_series = rolling_return - (beta_series * active_engine.benchmark_returns.rolling(60).mean())
        info_ratio_series = (active_engine.portfolio_returns - active_engine.benchmark_returns).rolling(60).mean() / (active_engine.portfolio_returns - active_engine.benchmark_returns).rolling(60).std().replace(0, np.nan)
        rolling_metrics = pd.DataFrame({"Rolling Beta": beta_series, "Rolling Alpha": alpha_series, "Rolling Information Ratio": info_ratio_series}).dropna()
        st.plotly_chart(px.line(rolling_metrics, title="Rolling Risk-Adjusted Metrics"), use_container_width=True)

    st.plotly_chart(px.histogram(active_engine.portfolio_returns, nbins=60, title="Return Distribution"), use_container_width=True)

with factors_tab:
    st.subheader("Factor exposure")
    st.caption(
        "Genuine factor exposures estimated via returns-based style analysis: the portfolio's own aggregate daily return series "
        "is regressed against tradable proxy-ETF factor returns (Market=SPY, Size=IWM, Value=IWD, Momentum=MTUM, Quality=QUAL, "
        "Low Volatility=USMV), sourced live from Yahoo Finance."
    )
    try:
        factor_returns = load_factor_returns()
        factor_model = estimate_multi_factor_exposures(active_engine.portfolio_returns, factor_returns)
        factor_error: str | None = None
    except Exception as exc:
        factor_model = None
        factor_error = str(exc)

    if factor_error:
        st.warning(f"Could not load factor-proxy ETF data ({factor_error}).")
    elif factor_model is not None:
        exposure_frame = pd.DataFrame(
            {"Factor": list(factor_model["exposures"].keys()), "Exposure (beta)": list(factor_model["exposures"].values())}
        )
        st.dataframe(exposure_frame.round(4), use_container_width=True)
        factor_cols = st.columns(3)
        for index, (factor, value) in enumerate(factor_model["exposures"].items()):
            with factor_cols[index % 3]:
                render_metric_card(factor, f"{value:.3f}", f"Portfolio's regression beta to the {factor} factor proxy", "info")

        model_cols = st.columns(3)
        with model_cols[0]:
            render_metric_card("Annualised Alpha", f"{factor_model['alpha_annualised']:.2%}", "Return unexplained by the factor model, annualised", "success")
        with model_cols[1]:
            render_metric_card("R-squared", f"{factor_model['r_squared']:.3f}", "Share of portfolio return variance explained by the factors", "info")
        with model_cols[2]:
            render_metric_card("Observations", f"{factor_model['n_observations']}", "Number of overlapping trading days used in the regression", "info")

    st.subheader("Return Distribution Statistics")
    st.caption("Plain descriptive statistics of the holdings' return distributions. These are not factor exposures.")
    distribution_stats = compute_return_distribution_statistics(active_engine.returns)
    stats_labels = {
        "average_daily_return": "Average Daily Return",
        "average_volatility": "Average Volatility",
        "average_skewness": "Average Skewness",
        "average_kurtosis": "Average Kurtosis",
        "return_dispersion_across_holdings": "Return Dispersion Across Holdings",
        "volatility_dispersion_across_holdings": "Volatility Dispersion Across Holdings",
    }
    stats_frame = pd.DataFrame(
        {"Statistic": [stats_labels[key] for key in distribution_stats], "Value": list(distribution_stats.values())}
    )
    st.dataframe(stats_frame.round(4), use_container_width=True)
    stats_cols = st.columns(3)
    for index, (key, value) in enumerate(distribution_stats.items()):
        with stats_cols[index % 3]:
            render_metric_card(stats_labels[key], f"{value:.4f}", "Descriptive statistic of the holdings' return distribution", "info")

with holdings_tab:
    st.subheader("Holdings drill-down")
    selected_ticker = st.selectbox("Select a holding", active_engine.prices.columns)
    holding_metrics = active_engine.get_holding_metrics(selected_ticker)
    holding_cols = st.columns(4)
    with holding_cols[0]:
        render_metric_card("Current Price", f"${holding_metrics['current_price']:.2f}", "Latest traded price", "info")
    with holding_cols[1]:
        render_metric_card("Portfolio Weight", f"{holding_metrics['portfolio_weight']:.2%}", "Position size in the portfolio", "info")
    with holding_cols[2]:
        render_metric_card("Beta", f"{holding_metrics['beta']:.3f}", "Sensitivity to benchmark", "info")
    with holding_cols[3]:
        render_metric_card("Volatility", f"{holding_metrics['volatility']:.3f}", "Annualised asset volatility", "warning")

    detail_cols = st.columns(4)
    with detail_cols[0]:
        render_metric_card("Contribution to Risk", f"{holding_metrics['contribution_to_portfolio_risk']:.3f}", "Marginal contribution to portfolio risk", "info")
    with detail_cols[1]:
        render_metric_card("Contribution to VaR", f"{holding_metrics['contribution_to_var']:.3f}", "Contribution to simulated VaR", "danger")
    with detail_cols[2]:
        render_metric_card("Correlation", f"{holding_metrics['correlation']:.3f}", "Correlation with the benchmark", "info")
    with detail_cols[3]:
        render_metric_card("Drawdown", f"{holding_metrics['drawdown']:.3f}", "Peak-to-trough loss", "warning")

    st.plotly_chart(px.line(active_engine.prices[selected_ticker].tail(180), title=f"{selected_ticker} Price History"), use_container_width=True)

with optimisation_tab:
    st.subheader("Portfolio optimisation")
    if optimisation_universe_error:
        st.warning(f"Could not build the requested optimisation universe ({optimisation_universe_error}). Falling back to current portfolio tickers.")

    failed_tickers = st.session_state.get("failed_tickers", [])
    if failed_tickers:
        preview = ", ".join(failed_tickers[:12])
        suffix = "..." if len(failed_tickers) > 12 else ""
        st.caption(f"Excluded {len(failed_tickers)} tickers with unavailable or sparse Yahoo data: {preview}{suffix}")

    metadata_lookup_skipped = int(st.session_state.get("metadata_lookup_skipped", 0) or 0)
    if metadata_lookup_skipped:
        st.caption(
            f"Skipped detailed sector/country metadata lookups for {metadata_lookup_skipped} tickers to keep the app responsive."
        )

    st.caption("Weight bounds are fixed at 0% minimum and 100% maximum.")
    min_expected_return_floor = st.number_input(
        "Minimum expected return floor",
        min_value=-0.20,
        max_value=0.30,
        value=0.06,
        step=0.01,
        key="opt_min_expected_return_floor",
        help="The optimiser maximises Sharpe ratio subject to achieving at least this annualised expected return. "
        "It is a lower bound only; if the best-Sharpe portfolio already clears this floor, the floor has no effect.",
    )
    volatility_sanity_floor = st.slider(
        "Volatility sanity floor",
        min_value=0.00,
        max_value=0.20,
        value=0.05,
        step=0.01,
        key="opt_volatility_floor",
        help="Prevents unrealistically tiny volatility estimates from inflating Sharpe.",
    )
    st.caption("Sector weight sliders are disabled; the optimiser now runs with unconstrained sector weights.")
    use_shrinkage_estimates = st.checkbox(
        "Use robust (shrinkage) risk/return estimates",
        value=True,
        key="opt_use_shrinkage",
        help="Blends noisy historical means and covariances toward stable targets (Ledoit-Wolf shrinkage). "
        "Prevents the optimiser from chasing estimation noise, which otherwise causes unstable, overly concentrated, or artificially low-volatility portfolios in large universes.",
    )

    universe_floor_binding = min_expected_return_floor > suggested_target_return
    current_floor_binding = min_expected_return_floor > current_portfolio_natural_return
    st.caption(
        f"Natural (unconstrained) best-Sharpe return: {suggested_target_return:.2%} for the optimisation universe, "
        f"{current_portfolio_natural_return:.2%} for your current portfolio. "
        f"Your floor of {min_expected_return_floor:.2%} is "
        f"{'binding' if universe_floor_binding else 'not binding'} for the universe and "
        f"{'binding' if current_floor_binding else 'not binding'} for your current portfolio. "
        "When binding, a higher floor pushes the optimiser further along the efficient frontier, which naturally increases both return and volatility — this is expected, not an error."
    )

    opt_cols = st.columns(4)
    with opt_cols[0]:
        render_metric_card("Max Sharpe Return", f"{max_sharpe['expected_return']:.2%}", "Expected return of the Sharpe-maximising portfolio", "success")
    with opt_cols[1]:
        render_metric_card("Max Sharpe Volatility", f"{max_sharpe['expected_volatility']:.2%}", "Expected volatility", "warning")
    with opt_cols[2]:
        render_metric_card("Max Sharpe Ratio", f"{max_sharpe['sharpe_ratio']:.3f}", "Risk-adjusted return of the optimum", "success")
    with opt_cols[3]:
        render_metric_card("Unconstrained Sharpe Return", f"{suggested_target_return:.2%}", "Return of the Sharpe-maximising portfolio with no return floor applied, shown for reference", "info")

    st.subheader("Portfolio builder")
    st.caption("Whichever mode is selected here drives all metrics and charts throughout the entire app, including Overview, Risk, VaR, Stress Testing, Correlation, Performance, Factors, and Holdings.")
    builder_mode = st.radio(
        "Builder mode",
        ["Manual weights", "Use current weights", "Use optimised weights", "Build from scratch"],
        horizontal=True,
        key="builder_mode_radio",
    )
    scratch_max_positions = st.number_input(
        "Max positions for build from scratch",
        min_value=1,
        max_value=5000,
        value=_default_scratch_max_positions,
        step=1,
        key="opt_scratch_max_positions",
        help="Limits how many tickers the scratch-builder may select from the universe. Values above the universe size are treated as 'no practical cap'. This only affects Build from scratch.",
    )
    if builder_mode == "Use current weights":
        st.caption("This mode reuses the weights from your active portfolio and does not change the optimisation universe.")
    elif builder_mode == "Use optimised weights":
        st.caption("This mode applies the optimal weights computed for your current portfolio holdings.")
    elif builder_mode == "Build from scratch":
        st.caption(f"Fresh allocation built from the selected universe using a separate scratch search. Expected return {scratch_metrics['expected_return']:.2%}, volatility {scratch_metrics['expected_volatility']:.2%}, Sharpe {scratch_metrics['sharpe_ratio']:.3f}.")
    else:
        st.caption("This mode uses manual weights and does not alter the optimisation universe.")

    builder_weights_text = st.text_input(
        "Weights (comma separated)",
        value=default_builder_weights_text,
        key=builder_weights_key,
    )
    try:
        builder_weights = np.array([float(item.strip()) for item in builder_weights_text.split(",") if item.strip()], dtype=float)
        if len(builder_weights) != len(builder_engine.prices.columns):
            st.warning("Please enter one weight per holding.")
            builder_weights = np.asarray(default_weights, dtype=float)
            if len(builder_weights) != len(builder_engine.prices.columns):
                builder_weights = np.full(len(builder_engine.prices.columns), 1 / len(builder_engine.prices.columns))
    except ValueError:
        st.warning("Weights must be numeric.")
        builder_weights = np.asarray(default_weights, dtype=float)
        if len(builder_weights) != len(builder_engine.prices.columns):
            builder_weights = np.full(len(builder_engine.prices.columns), 1 / len(builder_engine.prices.columns))

    builder_metrics = builder_engine.evaluate_weights(builder_weights)
    builder_active_tickers = [ticker for ticker, weight in zip(builder_engine.prices.columns, builder_weights) if weight > 1e-4]
    current_active_tickers = [ticker for ticker, weight in zip(engine.prices.columns, engine.weights) if weight > 1e-4]
    overlap_summary = compute_portfolio_overlap(builder_active_tickers, current_active_tickers)
    if overlap_summary["builder_count"]:
        overlap_detail = ", ".join(overlap_summary["overlap_tickers"]) if overlap_summary["overlap_tickers"] else "none"
        st.caption(
            f"Overlap with current portfolio: {overlap_summary['overlap_count']} of {overlap_summary['builder_count']} "
            f"builder holdings ({overlap_summary['overlap_ratio']:.0%}) also appear in your current portfolio: {overlap_detail}."
        )
    builder_cols = st.columns(4)
    with builder_cols[0]:
        render_metric_card("Builder Return", f"{builder_metrics['expected_return']:.2%}", "Expected return for the custom allocation", "success")
    with builder_cols[1]:
        render_metric_card("Builder Volatility", f"{builder_metrics['expected_volatility']:.2%}", "Expected volatility for the custom allocation", "warning")
    with builder_cols[2]:
        render_metric_card("Builder Sharpe", f"{builder_metrics['sharpe_ratio']:.3f}", "Risk-adjusted return for the custom allocation", "success")
    with builder_cols[3]:
        render_metric_card("Concentration Score", f"{builder_metrics['concentration_score']:.3f}", "Herfindahl concentration of the selected weights", "info")

    comparison_frame = pd.DataFrame(
        {
            "Portfolio": ["Current", "Builder"],
            "Expected Return": [engine.evaluate_weights(engine.weights)["expected_return"], builder_metrics["expected_return"]],
            "Volatility": [engine.evaluate_weights(engine.weights)["expected_volatility"], builder_metrics["expected_volatility"]],
            "Sharpe": [engine.evaluate_weights(engine.weights)["sharpe_ratio"], builder_metrics["sharpe_ratio"]],
        }
    )
    st.dataframe(comparison_frame.round(4))

    current_weights_frame = pd.DataFrame(
        dict(zip(["Ticker", "Weight"], drop_zero_weight_entries(list(engine.prices.columns), engine.weights)))
    ).sort_values("Weight", ascending=False)
    builder_weights_frame = pd.DataFrame(
        dict(zip(["Ticker", "Weight"], drop_zero_weight_entries(list(builder_engine.prices.columns), builder_weights)))
    ).sort_values("Weight", ascending=False)
    st.subheader("Builder ticker weights")
    st.dataframe(builder_weights_frame.style.format({"Weight": "{:.2%}"}), use_container_width=True)

    st.subheader("Personal portfolio weight adjuster")
    st.dataframe(current_weights_frame.style.format({"Weight": "{:.2%}"}), use_container_width=True)

    frontier_plot = frontier.copy()
    frontier_plot = frontier_plot.replace([np.inf, -np.inf], np.nan)
    frontier_plot = frontier_plot.dropna(subset=["volatility", "target_return", "sharpe"])
    if frontier_plot.empty:
        st.info("No usable efficient-frontier points were produced for this portfolio configuration.")
    else:
        frontier_plot["bubble_size"] = frontier_plot["sharpe"].fillna(0.0).abs().clip(lower=5, upper=40)
        st.plotly_chart(
            px.scatter(
                frontier_plot,
                x="volatility",
                y="target_return",
                size="bubble_size",
                color="sharpe",
                title="Efficient Frontier",
            ),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Maximum Sharpe weights")
        sharpe_frame = pd.DataFrame(
            dict(zip(["Asset", "Weight"], drop_zero_weight_entries(list(optimisation_engine.prices.columns), max_sharpe["weights"])))
        )
        st.dataframe(sharpe_frame.sort_values("Weight", ascending=False))
    with col2:
        st.subheader("Minimum variance weights")
        variance_frame = pd.DataFrame(
            dict(zip(["Asset", "Weight"], drop_zero_weight_entries(list(optimisation_engine.prices.columns), min_variance["weights"])))
        )
        st.dataframe(variance_frame.sort_values("Weight", ascending=False))
