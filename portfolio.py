from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


@dataclass
class PortfolioAnalyticsEngine:
    prices: pd.DataFrame
    weights: np.ndarray | None = None
    benchmark: pd.Series | None = None
    benchmark_prices: pd.DataFrame | None = None
    asset_metadata: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self._quality_prices = self.prices.sort_index().copy()
        self.prices = self.prices.sort_index()
        self.prices = self.prices.replace([np.inf, -np.inf], np.nan)
        self.prices = self.prices.dropna(axis=1, how="all")
        self.prices = self.prices.ffill().bfill()
        self.prices = self.prices.dropna(axis=1, how="all")
        if self.prices.empty or len(self.prices.columns) == 0:
            raise ValueError("Portfolio price data is empty after cleaning.")
        self.weights = self.weights if self.weights is not None else np.ones(len(self.prices.columns)) / len(self.prices.columns)
        self.weights = np.asarray(self.weights, dtype=float)
        if len(self.weights) != len(self.prices.columns):
            raise ValueError("The number of weights must match the number of assets.")
        self.returns = self.compute_daily_returns()
        self.portfolio_returns = self.compute_portfolio_returns()
        self.asset_metadata = self.asset_metadata or {}
        self.benchmark_returns = self._compute_benchmark_returns()

    def compute_daily_returns(self) -> pd.DataFrame:
        returns = np.log(self.prices / self.prices.shift(1))
        returns = returns.replace([np.inf, -np.inf], np.nan)
        returns = returns.dropna(how="all")
        return returns.fillna(0.0)

    def compute_portfolio_returns(self) -> pd.Series:
        return pd.Series(self.returns.dot(self.weights), index=self.returns.index, name="portfolio")

    def _compute_benchmark_returns(self) -> pd.Series | None:
        if self.benchmark is None:
            return None
        benchmark_series = pd.Series(self.benchmark, index=self.benchmark.index)
        benchmark_series.name = "benchmark"
        benchmark_returns = np.log(benchmark_series / benchmark_series.shift(1)).dropna()
        benchmark_returns = benchmark_returns.reindex(self.returns.index).dropna()
        return benchmark_returns

    def build_overview_metrics(self) -> dict[str, float | int | str]:
        if self.prices.empty:
            last_prices = pd.Series(index=self.prices.columns, dtype=float)
            portfolio_value = 0.0
            largest_holding = "N/A"
            daily_pnl = weekly_pnl = monthly_return = annual_return = total_return = 0.0
        else:
            last_prices = self.prices.iloc[-1]
            portfolio_value = float((last_prices * self.weights).sum())
            largest_holding = str(last_prices.idxmax()) if not last_prices.empty else "N/A"
            if self.portfolio_returns.empty:
                daily_pnl = weekly_pnl = monthly_return = annual_return = total_return = 0.0
            else:
                daily_pnl = float(self.portfolio_returns.iloc[-1] * 10000)
                weekly_pnl = float(self.portfolio_returns.tail(min(5, len(self.portfolio_returns))).sum() * 10000)
                monthly_return = float(self.portfolio_returns.tail(min(21, len(self.portfolio_returns))).mean() * 252)
                annual_return = float(self.portfolio_returns.mean() * 252)
                total_return = float((1 + self.portfolio_returns).prod() - 1)

        return {
            "portfolio_value": portfolio_value,
            "daily_pnl": daily_pnl,
            "weekly_pnl": weekly_pnl,
            "monthly_return": monthly_return,
            "annual_return": annual_return,
            "total_return": total_return,
            "number_of_holdings": int(len(self.prices.columns)),
            "largest_holding": largest_holding,
            "cash_allocation": 0.0,
        }

    def get_data_quality_summary(self) -> dict[str, dict[str, Any]]:
        """Return a simple per-ticker quality summary for the current price history."""
        summary: dict[str, dict[str, Any]] = {}
        quality_prices = getattr(self, "_quality_prices", self.prices)
        for ticker in quality_prices.columns:
            series = quality_prices[ticker]
            non_null = int(series.notna().sum())
            total = int(len(series))
            missing = total - non_null
            status = "ok"
            if missing > 0:
                status = "warning"
            if non_null <= 1:
                status = "warning"
            summary[ticker] = {
                "status": status,
                "non_null_points": non_null,
                "missing_points": missing,
                "coverage": round(non_null / total, 3) if total else 0.0,
            }
        return summary

    def get_holding_metrics(self, ticker: str) -> dict[str, float | str]:
        """Return detailed metrics for a selected holding."""
        asset_returns = self.returns[ticker]
        benchmark = self.benchmark_returns
        beta = 0.0
        if benchmark is not None and benchmark.std() != 0:
            beta = float(asset_returns.cov(benchmark) / benchmark.var())
        volatility = float(asset_returns.std() * np.sqrt(252)) if not asset_returns.empty else 0.0
        drawdown = float(1 - (1 + asset_returns).cumprod().div((1 + asset_returns).cumprod().cummax()).min()) if not asset_returns.empty else 0.0
        daily_return = float(asset_returns.iloc[-1]) if not asset_returns.empty else 0.0
        monthly_return = float(asset_returns.tail(min(21, len(asset_returns))).mean() * 252) if not asset_returns.empty else 0.0
        weight = float(self.weights[list(self.prices.columns).index(ticker)])
        covariance_matrix = self.returns.cov().to_numpy() * 252 if not self.returns.empty else np.zeros((len(self.prices.columns), len(self.prices.columns)))
        portfolio_variance = float(self.weights @ covariance_matrix @ self.weights) if covariance_matrix.size else 0.0
        marginal_risk = covariance_matrix @ self.weights if covariance_matrix.size else np.zeros(len(self.prices.columns))
        contribution_to_risk = float((weight * marginal_risk[list(self.prices.columns).index(ticker)]) / portfolio_variance) if portfolio_variance else 0.0
        contribution_to_var = float(contribution_to_risk * 100.0)
        return {
            "current_price": float(self.prices[ticker].iloc[-1]) if not self.prices.empty else 0.0,
            "portfolio_weight": weight,
            "beta": beta,
            "volatility": volatility,
            "contribution_to_portfolio_risk": contribution_to_risk,
            "contribution_to_var": contribution_to_var,
            "correlation": float(asset_returns.corr(benchmark)) if benchmark is not None and not asset_returns.empty else 0.0,
            "drawdown": drawdown,
            "daily_return": daily_return,
            "monthly_return": monthly_return,
        }

    def evaluate_weights(self, weights: np.ndarray | list[float]) -> dict[str, float]:
        """Evaluate a user-defined allocation across return, risk, and concentration metrics."""
        weight_array = np.asarray(weights, dtype=float)
        if len(weight_array) != len(self.prices.columns):
            raise ValueError("The number of weights must match the number of assets.")
        if np.any(weight_array < 0):
            raise ValueError("Weights must be non-negative.")
        if np.sum(weight_array) <= 0:
            raise ValueError("Weights must sum to a positive value.")
        weight_array = weight_array / weight_array.sum()
        annualised_returns = self.returns.mean() * 252
        covariance_matrix = self.returns.cov() * 252
        expected_return = float(weight_array @ annualised_returns)
        variance = float(weight_array @ covariance_matrix.to_numpy() @ weight_array)
        expected_volatility = float(np.sqrt(variance)) if variance > 0 else 0.0
        sharpe_ratio = (expected_return - 0.0) / expected_volatility if expected_volatility else 0.0
        concentration_score = float(np.sum(weight_array**2))
        return {
            "expected_return": expected_return,
            "expected_volatility": expected_volatility,
            "sharpe_ratio": sharpe_ratio,
            "concentration_score": concentration_score,
            "max_position": float(weight_array.max()),
        }

    def plot_portfolio_value(self) -> go.Figure:
        cumulative = (1 + self.portfolio_returns).cumprod()
        frame = pd.DataFrame({"Date": cumulative.index, "Portfolio Value": cumulative.values})
        fig = px.line(frame, x="Date", y="Portfolio Value", title="Portfolio Value Over Time")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), hovermode="x unified")
        return fig

    def plot_cumulative_return(self) -> go.Figure:
        cumulative = (1 + self.portfolio_returns).cumprod()
        frame = pd.DataFrame({"Date": cumulative.index, "Cumulative Return": cumulative.values})
        fig = px.area(frame, x="Date", y="Cumulative Return", title="Cumulative Return")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20))
        return fig

    def plot_daily_returns(self) -> go.Figure:
        fig = px.histogram(self.portfolio_returns, nbins=40, title="Daily Return Distribution")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20))
        return fig

    def plot_sector_allocation(self) -> go.Figure:
        sector_map: dict[str, float] = {}
        for ticker, weight in zip(self.prices.columns, self.weights):
            sector = self.asset_metadata.get(ticker, {}).get("sector", "Unknown")
            sector_map[sector] = sector_map.get(sector, 0.0) + float(weight)
        fig = px.pie(names=list(sector_map.keys()), values=list(sector_map.values()), title="Sector Allocation")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20))
        return fig

    def plot_country_allocation(self) -> go.Figure:
        country_map: dict[str, float] = {}
        for ticker, weight in zip(self.prices.columns, self.weights):
            country = self.asset_metadata.get(ticker, {}).get("country", "Unknown")
            country_map[country] = country_map.get(country, 0.0) + float(weight)
        fig = px.pie(names=list(country_map.keys()), values=list(country_map.values()), title="Country Allocation")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20))
        return fig

    def plot_asset_allocation(self) -> go.Figure:
        fig = px.pie(names=list(self.prices.columns), values=self.weights * 100, title="Asset Allocation")
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20))
        return fig
