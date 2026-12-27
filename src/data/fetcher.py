"""
Market Data Ingestion Module
Fetches real-time and historical OHLCV data from Yahoo Finance with
intraday period validation, TTL caching, and truthful error reporting.
"""

import logging
import re
import threading
import time
from typing import Dict, Tuple

import pandas as pd
import yfinance as yf

from src.config import DEFAULT_TICKER, DEFAULT_TIMEFRAME, INTRADAY_MAX_PERIOD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MarketDataFetcher")

# Bounded, thread-safe in-memory TTL cache: (ticker, period, interval) -> (timestamp, DataFrame)
_DATA_CACHE: Dict[Tuple[str, str, str], Tuple[float, pd.DataFrame]] = {}
_CACHE_LOCK = threading.RLock()
CACHE_TTL_SECONDS = 300  # 5 minutes
MAX_CACHE_ENTRIES = 128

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
        interval_norm = str(interval).strip().lower()
        max_period = INTRADAY_MAX_PERIOD.get(interval_norm)
        if not max_period:
            return period

        req_days = MarketDataFetcher._parse_period_days(period)
        max_days = _PERIOD_DAYS[max_period]
        if req_days > max_days:
            logger.info(
                f"Clamping period '{period}' -> '{max_period}' for interval '{interval_norm}' (yfinance limit)."
            )
            return max_period
        return period

    @staticmethod
    def _purge_expired_and_evict_locked(now: float) -> None:
        """Purges expired entries and evicts oldest entries when cache reaches capacity.

        Caller must hold ``_CACHE_LOCK``.
        """
        expired_keys = [
            key for key, (ts, _) in _DATA_CACHE.items() if (now - ts) >= CACHE_TTL_SECONDS
        ]
        for key in expired_keys:
            del _DATA_CACHE[key]

        while len(_DATA_CACHE) >= MAX_CACHE_ENTRIES:
            oldest_key = min(_DATA_CACHE, key=lambda k: _DATA_CACHE[k][0])
            del _DATA_CACHE[oldest_key]

    @staticmethod
    def clear_cache() -> None:
        """Clears the in-memory OHLCV TTL cache."""
        with _CACHE_LOCK:
            _DATA_CACHE.clear()

    @staticmethod
    def fetch_data(
        ticker: str = DEFAULT_TICKER,
        period: str = "2y",
        interval: str = DEFAULT_TIMEFRAME,
        allow_fallback: bool = False,
        use_cache: bool = True,
        max_retries: int = 0,
    ) -> pd.DataFrame:
        """
        Downloads historical price data and returns a clean, single-level DataFrame
        containing Open, High, Low, Close, Adj Close, and Volume indexed by timestamp.

        By default, invalid/empty tickers return an empty DataFrame instead of
        silently substituting DEFAULT_TICKER.
        """
        clean_ticker = str(ticker).strip() if ticker is not None else ""
        if not clean_ticker or any(ch.isspace() for ch in clean_ticker):
            logger.warning(f"Invalid ticker '{ticker}': empty or contains whitespace.")
            return pd.DataFrame()

        clean_interval = str(interval).strip().lower()
        effective_period = MarketDataFetcher.resolve_period(period, clean_interval)
        cache_key = (clean_ticker.upper(), effective_period, clean_interval)

        if use_cache:
            with _CACHE_LOCK:
                if cache_key in _DATA_CACHE:
                    cached_ts, cached_df = _DATA_CACHE[cache_key]
                    if (time.monotonic() - cached_ts) < CACHE_TTL_SECONDS:
                        logger.info(
                            f"Cache hit for [{clean_ticker}] ({effective_period} / {clean_interval})."
                        )
                        return cached_df.copy()
                    del _DATA_CACHE[cache_key]

        logger.info(
            f"Fetching market data for [{clean_ticker}] | Period: {effective_period} | Interval: {clean_interval}..."
        )

        attempts = 1 + max(0, int(max_retries))
        data = pd.DataFrame()
        for attempt in range(attempts):
            try:
                data = yf.download(
                    tickers=clean_ticker,
                    period=effective_period,
                    interval=clean_interval,
                    ignore_tz=True,
                    prepost=False,
                    auto_adjust=False,  # Retain separate 'Adj Close' column
                    progress=False,
                )
            except Exception as e:
                logger.error(
                    f"Failed to download data for {clean_ticker} (attempt {attempt + 1}/{attempts}): {e}"
                )
                data = pd.DataFrame()
                if attempt + 1 < attempts:
                    continue
                return pd.DataFrame()

            if data is not None and not data.empty:
                break
            if attempt + 1 < attempts:
                logger.info(
                    f"Empty response for '{clean_ticker}' (attempt {attempt + 1}/{attempts}); retrying..."
                )

        if data is None or data.empty:
            logger.warning(f"No data returned for '{clean_ticker}' ({effective_period}/{clean_interval}).")
            if allow_fallback and clean_ticker.upper() != DEFAULT_TICKER:
                logger.warning(f"Falling back to default ticker ({DEFAULT_TICKER})...")
                return MarketDataFetcher.fetch_data(
                    ticker=DEFAULT_TICKER,
                    period=effective_period,
                    interval=clean_interval,
                    allow_fallback=False,
                    use_cache=use_cache,
                    max_retries=max_retries,
                )
            return pd.DataFrame()

        # Handle yfinance MultiIndex column behavior
        if isinstance(data.columns, pd.MultiIndex):
            data = data.copy()
            data.columns = data.columns.get_level_values(0)

        if data.columns.duplicated().any():
            dup_cols = sorted({str(c) for c in data.columns[data.columns.duplicated()]})
            logger.warning(
                f"Duplicate columns {dup_cols} detected for '{clean_ticker}'; rejecting malformed response."
            )
            return pd.DataFrame()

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
            logger.warning(f"Missing columns {missing} for '{clean_ticker}'.")
            if allow_fallback and clean_ticker.upper() != DEFAULT_TICKER:
                return MarketDataFetcher.fetch_data(
                    ticker=DEFAULT_TICKER,
                    period=effective_period,
                    interval=clean_interval,
                    allow_fallback=False,
                    use_cache=use_cache,
                    max_retries=max_retries,
                )
            return pd.DataFrame()

        # Clean duplicate timestamps, drop all-NaN OHLC rows, and sort ascending
        data = data.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
        data = data[~data.index.duplicated(keep="first")].sort_index()

        if data.empty:
            logger.warning(f"All returned rows were NaN for '{clean_ticker}'.")
            return pd.DataFrame()

        if use_cache:
            with _CACHE_LOCK:
                now = time.monotonic()
                if cache_key in _DATA_CACHE:
                    del _DATA_CACHE[cache_key]
                MarketDataFetcher._purge_expired_and_evict_locked(now)
                _DATA_CACHE[cache_key] = (now, data.copy())

        logger.info(f"Successfully loaded {len(data)} rows of market data for {clean_ticker}.")
        return data


# --- Standalone Verification Block ---
if __name__ == "__main__":
    df_test = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="1y", interval="1d")
    print("\n--- Market Data Fetcher Verification ---")
    print(df_test.tail(3))
