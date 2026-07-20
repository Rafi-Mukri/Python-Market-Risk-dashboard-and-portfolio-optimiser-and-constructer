from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from analytics.portfolio import PortfolioAnalyticsEngine


DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META", "TSLA", "SPY"]
PRESET_TICKERS = {
    "All": DEFAULT_TICKERS,
    "Default": DEFAULT_TICKERS,
    "Tech": ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META", "TSLA", "AMD", "INTC", "ADBE"],
    "Dividend": ["VOO", "VTI", "JPM", "PG", "KO", "PEP", "XOM", "CVX", "WMT", "JNJ"],
    "Growth": ["NVDA", "PLTR", "AMD", "SHOP", "SNOW", "CRM", "SQ", "ROKU", "DOCU", "PYPL"],
    "Mega Cap": ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "NVDA", "BRK.B", "LLY", "AVGO"],
}

MAX_METADATA_LOOKUPS = 120

# Proxy ETFs used to build genuine, tradable factor return series for the factor exposure
# model (returns-based style analysis), so the dashboard can source everything from Yahoo
# Finance without depending on Ken French's data library.
FACTOR_PROXY_TICKERS: dict[str, str] = {
    "Market": "SPY",
    "Size": "IWM",
    "Value": "IWD",
    "Momentum": "MTUM",
    "Quality": "QUAL",
    "Low Volatility": "USMV",
}


@st.cache_data(show_spinner=False)
def load_factor_returns() -> pd.DataFrame:
    """Download daily log returns for the factor-proxy ETFs used in the factor exposure model."""
    ticker_to_factor = {ticker: name for name, ticker in FACTOR_PROXY_TICKERS.items()}
    prices = download_price_history(list(FACTOR_PROXY_TICKERS.values()))
    prices = prices.rename(columns=ticker_to_factor)
    returns = np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna(how="all")
    return returns


def parse_ticker_input(raw_value: str) -> list[str]:
    """Parse pasted ticker input that may be comma-, newline-, or whitespace-separated."""
    if not raw_value:
        return []
    cleaned = raw_value.replace("\n", ",").replace(";", ",")
    parts = [part.strip().upper() for part in cleaned.split(",") if part.strip()]
    if not parts:
        return []
    parsed: list[str] = []
    for part in parts:
        parsed.extend(token for token in part.split() if token)

    # Normalise and deduplicate while preserving first-seen order.
    unique: list[str] = []
    seen: set[str] = set()
    for token in parsed:
        normalized = token.strip().upper().rstrip(".,;")
        if not normalized:
            continue
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def get_current_engine() -> PortfolioAnalyticsEngine:
    """Return the engine from session state or build a new default one."""
    if "portfolio_engine" in st.session_state:
        return st.session_state["portfolio_engine"]

    engine = load_portfolio_data()
    st.session_state["portfolio_engine"] = engine
    return engine


def resolve_universe_tickers(portfolio_tickers: list[str], optimiser_tickers: list[str]) -> list[str]:
    """Return the optimiser universe, falling back to the current portfolio tickers when blank."""
    if optimiser_tickers:
        return optimiser_tickers
    return portfolio_tickers


@st.cache_data(show_spinner=False)
def load_portfolio_data(
    uploaded_file: Any | None = None,
    tickers: list[str] | None = None,
    weights: list[float] | None = None,
    benchmark_ticker: str = "SPY",
) -> PortfolioAnalyticsEngine:
    """Load portfolio price history from Yahoo Finance or a user-uploaded CSV file."""
    if uploaded_file is not None:
        prices, weight_values = load_from_csv(uploaded_file)
        selected_tickers = list(prices.columns)
        selected_weights = weight_values if weight_values is not None else None
    else:
        selected_tickers = tickers or DEFAULT_TICKERS
        selected_weights = weights
        prices = download_price_history(selected_tickers)

    available_tickers = [ticker for ticker in selected_tickers if ticker in prices.columns]
    if not available_tickers:
        raise RuntimeError("No usable tickers were returned by Yahoo Finance for the selected universe.")
    prices = prices.loc[:, available_tickers]

    if selected_weights is None:
        selected_weights = np.ones(len(prices.columns), dtype=float) / len(prices.columns)
    elif len(selected_weights) != len(prices.columns):
        raise ValueError("The number of weights must match the number of assets.")

    selected_weights = np.asarray(selected_weights, dtype=float)
    selected_weights = selected_weights / selected_weights.sum()

    benchmark_prices = download_price_history([benchmark_ticker])[benchmark_ticker]
    metadata = fetch_metadata(prices.columns.tolist())
    return PortfolioAnalyticsEngine(
        prices=prices,
        weights=np.asarray(selected_weights, dtype=float),
        benchmark=benchmark_prices,
        benchmark_prices=benchmark_prices.to_frame(name=benchmark_ticker),
        asset_metadata=metadata,
    )


def load_from_csv(uploaded_file: Any) -> tuple[pd.DataFrame, list[float] | None]:
    """Load portfolio weights from a CSV file with ticker and optional weight columns."""
    frame = pd.read_csv(uploaded_file)
    if "ticker" in frame.columns:
        tickers = frame["ticker"].astype(str).tolist()
    elif "symbol" in frame.columns:
        tickers = frame["symbol"].astype(str).tolist()
    else:
        raise ValueError("CSV must contain a ticker or symbol column.")

    prices = download_price_history(tickers)
    weights = None
    if "weight" in frame.columns:
        weights = frame["weight"].astype(float).tolist()
    return prices, weights


@st.cache_data(show_spinner=False)
def download_price_history(tickers: list[str]) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance and clean missing data."""
    if not tickers:
        raise ValueError("At least one ticker is required.")

    # Large universes are more reliable when downloaded in manageable chunks.
    ordered_unique_tickers = list(dict.fromkeys(tickers))
    chunk_size = 100
    frames: list[pd.DataFrame] = []
    failed_tickers: list[str] = []

    for start in range(0, len(ordered_unique_tickers), chunk_size):
        chunk = ordered_unique_tickers[start : start + chunk_size]
        try:
            data = yf.download(chunk, period="2y", auto_adjust=True, progress=False)
        except Exception:
            failed_tickers.extend(chunk)
            continue

        if data.empty:
            failed_tickers.extend(chunk)
            continue

        if isinstance(data.columns, pd.MultiIndex):
            if "Close" not in data.columns.get_level_values(0):
                failed_tickers.extend(chunk)
                continue
            close_prices = data["Close"]
        else:
            close_prices = data

        if isinstance(close_prices, pd.Series):
            close_prices = close_prices.to_frame(name=chunk[0])

        close_prices = close_prices.dropna(how="all")
        if close_prices.empty:
            failed_tickers.extend(chunk)
            continue

        frames.append(close_prices)

    if not frames:
        raise RuntimeError(f"No market data returned for {tickers}.")

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.reindex(columns=ordered_unique_tickers)

    # Remove unusable columns, then forward/back fill sparse gaps in remaining histories.
    prices = prices.dropna(axis=1, how="all")
    prices = prices.ffill().bfill()
    min_history_points = 60
    coverage = prices.notna().sum(axis=0)
    prices = prices.loc[:, coverage >= min_history_points]

    if prices.empty:
        raise RuntimeError("No usable price history remained after filtering sparse or invalid tickers.")

    if failed_tickers:
        st.session_state["failed_tickers"] = failed_tickers

    return prices


@st.cache_data(show_spinner=False)
def fetch_metadata(tickers: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch basic sector/country metadata for the selected securities."""
    metadata: dict[str, dict[str, Any]] = {}

    if len(tickers) > MAX_METADATA_LOOKUPS:
        st.session_state["metadata_lookup_skipped"] = len(tickers)
        return {ticker: {"sector": "Unknown", "country": "Unknown", "industry": "Unknown"} for ticker in tickers}

    st.session_state["metadata_lookup_skipped"] = 0
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info or {}
            metadata[ticker] = {
                "sector": info.get("sector", "Unknown"),
                "country": info.get("country", "Unknown"),
                "industry": info.get("industry", "Unknown"),
            }
        except Exception:
            metadata[ticker] = {"sector": "Unknown", "country": "Unknown", "industry": "Unknown"}
    return metadata
