"""
Market Data Ingestion Module
Fetches real-time and historical OHLCV data from Yahoo Finance with
intraday period validation, TTL caching, and truthful error reporting.
"""

import logging
import re
import time
from typing import Dict, Tuple

import pandas as pd
import yfinance as yf

from src.config import DEFAULT_TICKER, DEFAULT_TIMEFRAME, INTRADAY_MAX_PERIOD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MarketDataFetcher")

# Simple in-memory TTL cache: (ticker, period, interval) -> (timestamp, DataFrame)
_DATA_CACHE: Dict[Tuple[str, str, str], Tuple[float, pd.DataFrame]] = {}
CACHE_TTL_SECONDS = 300  # 5 minutes

_PERIOD_DAYS = {
    "1d": 1,
    "5d": 5,
    "7d": 7,
    "1mo": 30,
    "3mo": 90,
    "6mo": 180,
    "1y": 365,
    "2y": 730,
    "5y": 1825,
    "10y": 3650,
    "60d": 60,
    "730d": 730,
    "max": 36500,
    "ytd": 365,
}


_PERIOD_PATTERN = re.compile(r"^(\d+)(d|wk|mo|y)$")


class MarketDataFetcher:
    """
    Handles robust downloading and formatting of OHLCV financial data.
    """

    @staticmethod
    def _parse_period_days(period: str) -> int:
        """Parses standard or arbitrary `<N>d`, `<N>wk`, `<N>mo`, `<N>y` periods into days."""
        normalized = str(period).strip().lower()
        if normalized in _PERIOD_DAYS:
            return _PERIOD_DAYS[normalized]
        match = _PERIOD_PATTERN.match(normalized)
        if match:
            qty = int(match.group(1))
            unit = match.group(2)
            multiplier = {"d": 1, "wk": 7, "mo": 30, "y": 365}[unit]
            return qty * multiplier
        return _PERIOD_DAYS.get("2y", 730)

    @staticmethod
    def resolve_period(period: str, interval: str) -> str:
        """
        Clamps requested lookback period to Yahoo Finance's allowed maximum
        for intraday intervals so requests don't silently return empty frames.
        """
        max_period = INTRADAY_MAX_PERIOD.get(interval)
        if not max_period:
            return period

        req_days = MarketDataFetcher._parse_period_days(period)
        max_days = _PERIOD_DAYS[max_period]
        if req_days > max_days:
            logger.info(
                f"Clamping period '{period}' -> '{max_period}' for interval '{interval}' (yfinance limit)."
            )
            return max_period
        return period

    @staticmethod
    def clear_cache() -> None:
        """Clears the in-memory OHLCV TTL cache."""
        _DATA_CACHE.clear()

    @staticmethod
    def fetch_data(
        ticker: str = DEFAULT_TICKER,
        period: str = "2y",
        interval: str = DEFAULT_TIMEFRAME,
        allow_fallback: bool = False,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Downloads historical price data and returns a clean, single-level DataFrame
        containing Open, High, Low, Close, Adj Close, and Volume indexed by timestamp.

        By default, invalid/empty tickers return an empty DataFrame instead of
        silently substituting DEFAULT_TICKER.
        """
        effective_period = MarketDataFetcher.resolve_period(period, interval)
        cache_key = (ticker.upper(), effective_period, interval)

        if use_cache and cache_key in _DATA_CACHE:
            cached_ts, cached_df = _DATA_CACHE[cache_key]
            if (time.monotonic() - cached_ts) < CACHE_TTL_SECONDS:
                logger.info(f"Cache hit for [{ticker}] ({effective_period} / {interval}).")
                return cached_df.copy()

        logger.info(
            f"Fetching market data for [{ticker}] | Period: {effective_period} | Interval: {interval}..."
        )

        try:
            data = yf.download(
                tickers=ticker,
                period=effective_period,
                interval=interval,
                ignore_tz=True,
                prepost=False,
                auto_adjust=False,  # Retain separate 'Adj Close' column
                progress=False,
            )
        except Exception as e:
            logger.error(f"Failed to download data for {ticker}: {e}")
            return pd.DataFrame()

        if data is None or data.empty:
            logger.warning(f"No data returned for '{ticker}' ({effective_period}/{interval}).")
            if allow_fallback and ticker != DEFAULT_TICKER:
                logger.warning(f"Falling back to default ticker ({DEFAULT_TICKER})...")
                return MarketDataFetcher.fetch_data(
                    ticker=DEFAULT_TICKER,
                    period=effective_period,
                    interval=interval,
                    allow_fallback=False,
                    use_cache=use_cache,
                )
            return pd.DataFrame()

        # Handle yfinance MultiIndex column behavior
        if isinstance(data.columns, pd.MultiIndex):
            data = data.copy()
            data.columns = data.columns.get_level_values(0)

        # Strip timezone info if yfinance returns a tz-aware DatetimeIndex
        if isinstance(data.index, pd.DatetimeIndex) and data.index.tz is not None:
            data = data.copy()
            data.index = data.index.tz_localize(None)

        # Some crypto/FX feeds omit Adj Close in newer yfinance versions
        if "Adj Close" not in data.columns and "Close" in data.columns:
            data = data.copy()
            data["Adj Close"] = data["Close"]

        # Validate required columns
        required_cols = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if not required_cols.issubset(set(data.columns)):
            missing = sorted(required_cols - set(data.columns))
            logger.warning(f"Missing columns {missing} for '{ticker}'.")
            if allow_fallback and ticker != DEFAULT_TICKER:
                return MarketDataFetcher.fetch_data(
                    ticker=DEFAULT_TICKER,
                    period=effective_period,
                    interval=interval,
                    allow_fallback=False,
                    use_cache=use_cache,
                )
            return pd.DataFrame()

        # Clean duplicate timestamps, drop all-NaN OHLC rows, and sort ascending
        data = data.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
        data = data[~data.index.duplicated(keep="first")].sort_index()

        if data.empty:
            logger.warning(f"All returned rows were NaN for '{ticker}'.")
            return pd.DataFrame()

        if use_cache:
            _DATA_CACHE[cache_key] = (time.monotonic(), data.copy())

        logger.info(f"Successfully loaded {len(data)} rows of market data for {ticker}.")
        return data


# --- Standalone Verification Block ---
if __name__ == "__main__":
    df_test = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="1y", interval="1d")
    print("\n--- Market Data Fetcher Verification ---")
    print(df_test.tail(3))
