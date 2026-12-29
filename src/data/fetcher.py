"""
Market Data Ingestion Module
Fetches real-time and full-history OHLCV data from Yahoo Finance with
international market coverage, intraday period clamping, split/dividend-safe
disk caching, currency metadata lookup, and truthful error reporting.
"""

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
import yfinance as yf

from src.config import (
    DATA_DIR,
    DEFAULT_TICKER,
    DEFAULT_TIMEFRAME,
    INTRADAY_MAX_PERIOD,
    get_full_history_period,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MarketDataFetcher")

# Bounded, thread-safe in-memory TTL cache: (ticker, period, interval) -> (timestamp, DataFrame)
_DATA_CACHE: Dict[Tuple[str, str, str], Tuple[float, pd.DataFrame]] = {}
_METADATA_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CACHE_LOCK = threading.RLock()
CACHE_TTL_SECONDS = 300  # 5 minutes
METADATA_TTL_SECONDS = 3600  # 1 hour
MAX_CACHE_ENTRIES = 128

DISK_CACHE_DIR = DATA_DIR / "ohlcv_cache"
DISK_TTL_INTRADAY_SECONDS = 15 * 60
DISK_TTL_DAILY_SECONDS = 6 * 3600
OVERLAP_PRICE_TOLERANCE = 1e-4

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
_VALID_TICKER_RE = re.compile(r"^[A-Za-z0-9\^][A-Za-z0-9.\^=\-]{0,31}$")


class MarketDataFetcher:
    """
    Handles robust downloading, caching, and formatting of OHLCV financial data.
    """

    @staticmethod
    def _validate_ticker(ticker: Optional[str]) -> str:
        """
        Validates and normalizes a ticker symbol.
        Accepts US equities, international suffixes (.NS, .BO, .L, .T, .DE, .PA,
        .HK, .TO, .AX, .SS, .SZ, .SW, .KS, .SI), crypto pairs (-USD, -EUR, -USDT),
        FX (=X), indices (^GSPC), and commodities (=F).
        Rejects empty strings, whitespace-containing multi-tickers, and HTML/control chars.
        """
        if ticker is None:
            return ""
        raw = str(ticker).strip()
        if not raw or any(ch.isspace() for ch in raw):
            return ""
        if ".." in raw or raw.endswith("."):
            return ""
        if not _VALID_TICKER_RE.match(raw):
            return ""
        return raw

    @staticmethod
    def _ticker_stem(clean_ticker: str) -> str:
        stripped = clean_ticker.lstrip("^")
        stem = re.split(r"[.\-=]", stripped)[0]
        return stem or clean_ticker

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
        """Clears the in-memory OHLCV and metadata TTL caches."""
        with _CACHE_LOCK:
            _DATA_CACHE.clear()
            _METADATA_CACHE.clear()

    @staticmethod
    def _normalize_ohlcv_df(data: Optional[pd.DataFrame], clean_ticker: str) -> pd.DataFrame:
        """Normalizes yfinance OHLCV frames into clean single-level ascending DatetimeIndex frames."""
        if data is None or data.empty:
            return pd.DataFrame()

        out = data.copy()

        # Handle yfinance MultiIndex column behavior
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = out.columns.get_level_values(0)

        if out.columns.duplicated().any():
            dup_cols = sorted({str(c) for c in out.columns[out.columns.duplicated()]})
            logger.warning(
                f"Duplicate columns {dup_cols} detected for '{clean_ticker}'; rejecting malformed response."
            )
            return pd.DataFrame()

        # Strip timezone info if yfinance returns a tz-aware DatetimeIndex
        if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
            out.index = out.index.tz_localize(None)

        # Some crypto/FX feeds omit Adj Close in newer yfinance versions
        if "Adj Close" not in out.columns and "Close" in out.columns:
            out["Adj Close"] = out["Close"]

        required_cols = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if not required_cols.issubset(set(out.columns)):
            missing = sorted(required_cols - set(out.columns))
            logger.warning(f"Missing columns {missing} for '{clean_ticker}'.")
            return pd.DataFrame()

        out = out.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
        out = out[pd.to_numeric(out["Adj Close"], errors="coerce") > 0]
        out = out[~out.index.duplicated(keep="first")].sort_index()
        return out

    @staticmethod
    def get_ticker_metadata(ticker: str) -> Dict[str, Any]:
        """
        Best-effort cached lookup of ticker ``currency`` and ``shortName`` via
        ``yf.Ticker(sym).fast_info`` / ``.info``, with safe fallback to
        ``"USD"`` and the ticker stem.
        """
        clean_ticker = MarketDataFetcher._validate_ticker(ticker)
        if not clean_ticker:
            return {"ticker": "", "currency": "USD", "shortName": ""}

        cache_key = clean_ticker.upper()
        with _CACHE_LOCK:
            if cache_key in _METADATA_CACHE:
                ts, cached_meta = _METADATA_CACHE[cache_key]
                if (time.monotonic() - ts) < METADATA_TTL_SECONDS:
                    return dict(cached_meta)
                del _METADATA_CACHE[cache_key]

        currency = "USD"
        short_name = MarketDataFetcher._ticker_stem(clean_ticker)

        try:
            ticker_obj = yf.Ticker(clean_ticker)
            fast_info = getattr(ticker_obj, "fast_info", None)
            if fast_info is not None:
                raw_curr = None
                if isinstance(fast_info, dict):
                    raw_curr = fast_info.get("currency")
                else:
                    try:
                        raw_curr = fast_info.get("currency") if hasattr(fast_info, "get") else getattr(fast_info, "currency", None)
                    except Exception:
                        raw_curr = getattr(fast_info, "currency", None)
                    if not isinstance(raw_curr, str):
                        try:
                            raw_curr = fast_info["currency"]
                        except Exception:
                            raw_curr = None
                if isinstance(raw_curr, str) and raw_curr.strip() and len(raw_curr.strip()) <= 10:
                    currency = raw_curr.strip().upper()

            try:
                info = getattr(ticker_obj, "info", None)
            except Exception:
                info = None
            if isinstance(info, dict):
                raw_name = info.get("shortName") or info.get("longName")
                if isinstance(raw_name, str) and raw_name.strip():
                    short_name = raw_name.strip()
                if currency == "USD":
                    info_curr = info.get("currency")
                    if isinstance(info_curr, str) and info_curr.strip() and len(info_curr.strip()) <= 10:
                        currency = info_curr.strip().upper()
        except Exception as exc:
            logger.debug(f"Metadata lookup fallback for {clean_ticker}: {exc}")

        meta = {
            "ticker": clean_ticker,
            "currency": currency,
            "shortName": short_name,
        }

        with _CACHE_LOCK:
            now = time.monotonic()
            expired = [k for k, (t, _) in _METADATA_CACHE.items() if (now - t) >= METADATA_TTL_SECONDS]
            for k in expired:
                del _METADATA_CACHE[k]
            while len(_METADATA_CACHE) >= MAX_CACHE_ENTRIES:
                oldest = min(_METADATA_CACHE, key=lambda k: _METADATA_CACHE[k][0])
                del _METADATA_CACHE[oldest]
            _METADATA_CACHE[cache_key] = (now, dict(meta))

        return meta

    @staticmethod
    def _attach_cached_currency(df: pd.DataFrame, clean_ticker: str) -> pd.DataFrame:
        """Attaches cached currency metadata without forcing extra network calls."""
        if df.empty:
            return df
        cache_key = clean_ticker.upper()
        currency = "USD"
        short_name = MarketDataFetcher._ticker_stem(clean_ticker)
        with _CACHE_LOCK:
            if cache_key in _METADATA_CACHE:
                ts, meta = _METADATA_CACHE[cache_key]
                if (time.monotonic() - ts) < METADATA_TTL_SECONDS:
                    currency = meta.get("currency", "USD")
                    short_name = meta.get("shortName", short_name)
        df.attrs["currency"] = currency
        df.attrs["short_name"] = short_name
        return df

    @staticmethod
    def _download_with_retries_and_fallback(
        clean_ticker: str,
        interval: str,
        period: Optional[str] = None,
        start: Optional[str] = None,
        max_retries: int = 2,
        enable_ticker_history_fallback: bool = True,
    ) -> pd.DataFrame:
        """
        Downloads OHLCV via ``yf.download`` with exponential backoff retries and
        falls back to ``yf.Ticker(clean_ticker).history(...)`` when empty or < 200 rows
        on daily+ intervals.
        """
        attempts = 1 + max(0, int(max_retries))
        norm_df = pd.DataFrame()
        dl_kwargs: Dict[str, Any] = {
            "tickers": clean_ticker,
            "interval": interval,
            "ignore_tz": True,
            "prepost": False,
            "auto_adjust": False,
            "progress": False,
        }
        if start is not None:
            dl_kwargs["start"] = start
        elif period is not None:
            dl_kwargs["period"] = period

        for attempt in range(attempts):
            try:
                raw = yf.download(**dl_kwargs)
                norm_df = MarketDataFetcher._normalize_ohlcv_df(raw, clean_ticker)
            except Exception as exc:
                logger.warning(
                    f"yf.download error for {clean_ticker} (attempt {attempt + 1}/{attempts}): {exc}"
                )
                norm_df = pd.DataFrame()

            if not norm_df.empty:
                break
            if attempt + 1 < attempts:
                backoff = min(2.0, 0.25 * (2**attempt))
                time.sleep(backoff)

        is_daily_plus = interval in ("1d", "1wk", "1mo")
        needs_history_fallback = enable_ticker_history_fallback and (
            norm_df.empty or (start is None and is_daily_plus and len(norm_df) < 200)
        )
        if needs_history_fallback:
            try:
                hist_kwargs: Dict[str, Any] = {
                    "interval": interval,
                    "auto_adjust": False,
                    "prepost": False,
                }
                if start is not None:
                    hist_kwargs["start"] = start
                elif period is not None:
                    hist_kwargs["period"] = period
                hist_raw = yf.Ticker(clean_ticker).history(**hist_kwargs)
                hist_norm = MarketDataFetcher._normalize_ohlcv_df(hist_raw, clean_ticker)
                if len(hist_norm) > len(norm_df):
                    logger.info(
                        f"Ticker.history fallback yielded {len(hist_norm)} rows for {clean_ticker} "
                        f"(yf.download had {len(norm_df)})."
                    )
                    norm_df = hist_norm
            except Exception as exc:
                logger.warning(f"Ticker.history fallback failed for {clean_ticker}: {exc}")

        return norm_df

    @staticmethod
    def _disk_cache_paths(cache_root: Path, clean_ticker: str, interval: str) -> Tuple[Path, Path]:
        safe_sym = re.sub(r"[^A-Za-z0-9_.-]", "_", clean_ticker.upper())
        stem = f"{safe_sym}__{interval}"
        return cache_root / f"{stem}.csv", cache_root / f"{stem}.meta.json"

    @staticmethod
    def _read_disk_cache(csv_path: Path, meta_path: Path, clean_ticker: str) -> Tuple[pd.DataFrame, float]:
        if not csv_path.is_file():
            return pd.DataFrame(), 0.0
        try:
            raw = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            df = MarketDataFetcher._normalize_ohlcv_df(raw, clean_ticker)
            fetched_at = csv_path.stat().st_mtime
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta.get("fetched_at"), (int, float)):
                        fetched_at = float(meta["fetched_at"])
                except Exception:
                    pass
            return df, fetched_at
        except Exception as exc:
            logger.warning(f"Corrupt disk cache {csv_path} ignored: {exc}")
            return pd.DataFrame(), 0.0

    @staticmethod
    def _write_disk_cache(
        csv_path: Path, meta_path: Path, df: pd.DataFrame, clean_ticker: str, interval: str
    ) -> None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        tmp_meta = meta_path.with_suffix(".json.tmp")
        df.to_csv(tmp_csv, index_label="Date")
        os.replace(tmp_csv, csv_path)
        meta_payload = {
            "ticker": clean_ticker.upper(),
            "interval": interval,
            "fetched_at": time.time(),
            "rows": int(len(df)),
        }
        tmp_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    @staticmethod
    def _clear_disk_cache_files(csv_path: Path, meta_path: Path) -> None:
        for path in (csv_path, meta_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def fetch_full_history(
        ticker: str = DEFAULT_TICKER,
        interval: str = DEFAULT_TIMEFRAME,
        use_disk_cache: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
        max_retries: int = 2,
    ) -> pd.DataFrame:
        """
        Fetches full listing history (``period="max"`` for daily+ intervals,
        ``INTRADAY_MAX_PERIOD`` for intraday) with ``yf.Ticker.history`` fallback,
        split/dividend-safe persistent disk caching, and currency metadata tagging.
        """
        clean_ticker = MarketDataFetcher._validate_ticker(ticker)
        if not clean_ticker:
            logger.warning(f"Invalid ticker '{ticker}': rejected.")
            return pd.DataFrame()

        clean_interval = str(interval).strip().lower()
        effective_period = get_full_history_period(clean_interval)
        ttl_sec = (
            DISK_TTL_INTRADAY_SECONDS
            if clean_interval in INTRADAY_MAX_PERIOD
            else DISK_TTL_DAILY_SECONDS
        )
        cache_root = Path(cache_dir) if cache_dir is not None else DISK_CACHE_DIR
        csv_path, meta_path = MarketDataFetcher._disk_cache_paths(
            cache_root, clean_ticker, clean_interval
        )

        if use_disk_cache:
            cached_df, fetched_at = MarketDataFetcher._read_disk_cache(
                csv_path, meta_path, clean_ticker
            )
            if not cached_df.empty:
                if (time.time() - fetched_at) < ttl_sec:
                    meta = MarketDataFetcher.get_ticker_metadata(clean_ticker)
                    cached_df.attrs["currency"] = meta["currency"]
                    cached_df.attrs["short_name"] = meta["shortName"]
                    return cached_df

                # Incremental delta refresh with 5-day overlap verification
                last_ts = pd.Timestamp(cached_df.index[-1])
                delta_start = (last_ts - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
                delta_df = MarketDataFetcher._download_with_retries_and_fallback(
                    clean_ticker=clean_ticker,
                    interval=clean_interval,
                    start=delta_start,
                    max_retries=max_retries,
                    enable_ticker_history_fallback=True,
                )
                overlap_idx = cached_df.index.intersection(delta_df.index)
                adjustment_mismatch = False
                if len(overlap_idx) > 0:
                    for col in ("Adj Close", "Close"):
                        old_px = cached_df.loc[overlap_idx, col].astype(float)
                        new_px = delta_df.loc[overlap_idx, col].astype(float)
                        valid = (old_px > 0) & (new_px > 0)
                        if valid.any():
                            max_diff = float(((new_px[valid] / old_px[valid]) - 1.0).abs().max())
                            if max_diff > OVERLAP_PRICE_TOLERANCE:
                                logger.warning(
                                    f"Split/dividend adjustment mismatch for {clean_ticker} "
                                    f"({col} max rel diff={max_diff:.6f} > {OVERLAP_PRICE_TOLERANCE}); "
                                    "discarding cache and re-fetching period='max'."
                                )
                                adjustment_mismatch = True
                                break
                    if not adjustment_mismatch:
                        combined = pd.concat([cached_df, delta_df])
                        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                        MarketDataFetcher._write_disk_cache(
                            csv_path, meta_path, combined, clean_ticker, clean_interval
                        )
                        meta = MarketDataFetcher.get_ticker_metadata(clean_ticker)
                        combined.attrs["currency"] = meta["currency"]
                        combined.attrs["short_name"] = meta["shortName"]
                        return combined
                else:
                    if not delta_df.empty:
                        logger.warning(
                            f"No timestamp overlap on incremental delta for {clean_ticker}; "
                            "discarding cache for full re-fetch."
                        )
                    adjustment_mismatch = True

                if adjustment_mismatch:
                    MarketDataFetcher._clear_disk_cache_files(csv_path, meta_path)

        full_df = MarketDataFetcher._download_with_retries_and_fallback(
            clean_ticker=clean_ticker,
            interval=clean_interval,
            period=effective_period,
            max_retries=max_retries,
            enable_ticker_history_fallback=True,
        )
        if full_df.empty:
            logger.warning(
                f"No full-history data returned for '{clean_ticker}' ({effective_period}/{clean_interval})."
            )
            return pd.DataFrame()

        if use_disk_cache:
            MarketDataFetcher._write_disk_cache(
                csv_path, meta_path, full_df, clean_ticker, clean_interval
            )

        meta = MarketDataFetcher.get_ticker_metadata(clean_ticker)
        full_df.attrs["currency"] = meta["currency"]
        full_df.attrs["short_name"] = meta["shortName"]
        logger.info(
            f"Loaded full history ({len(full_df)} rows, currency={meta['currency']}) for {clean_ticker}."
        )
        return full_df

    @staticmethod
    def fetch_data(
        ticker: str = DEFAULT_TICKER,
        period: str = "2y",
        interval: str = DEFAULT_TIMEFRAME,
        allow_fallback: bool = False,
        use_cache: bool = True,
        max_retries: int = 0,
        use_disk_cache: bool = False,
    ) -> pd.DataFrame:
        """
        Downloads historical price data and returns a clean, single-level DataFrame
        containing Open, High, Low, Close, Adj Close, and Volume indexed by timestamp.

        By default, invalid/empty tickers return an empty DataFrame instead of
        silently substituting DEFAULT_TICKER, and disk caching is disabled unless
        explicitly requested.
        """
        clean_ticker = MarketDataFetcher._validate_ticker(ticker)
        if not clean_ticker:
            logger.warning(f"Invalid ticker '{ticker}': empty, whitespace, or invalid characters.")
            return pd.DataFrame()

        clean_interval = str(interval).strip().lower()
        effective_period = MarketDataFetcher.resolve_period(period, clean_interval)
        if use_disk_cache and effective_period == "max":
            return MarketDataFetcher.fetch_full_history(
                ticker=clean_ticker,
                interval=clean_interval,
                use_disk_cache=True,
                max_retries=max_retries,
            )

        cache_key = (clean_ticker.upper(), effective_period, clean_interval)

        if use_cache:
            with _CACHE_LOCK:
                if cache_key in _DATA_CACHE:
                    cached_ts, cached_df = _DATA_CACHE[cache_key]
                    if (time.monotonic() - cached_ts) < CACHE_TTL_SECONDS:
                        logger.info(
                            f"Cache hit for [{clean_ticker}] ({effective_period} / {clean_interval})."
                        )
                        out = cached_df.copy()
                        return MarketDataFetcher._attach_cached_currency(out, clean_ticker)
                    del _DATA_CACHE[cache_key]

        logger.info(
            f"Fetching market data for [{clean_ticker}] | Period: {effective_period} | Interval: {clean_interval}..."
        )

        attempts = 1 + max(0, int(max_retries))
        raw_data = pd.DataFrame()
        for attempt in range(attempts):
            try:
                raw_data = yf.download(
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
                raw_data = pd.DataFrame()
                if attempt + 1 < attempts:
                    continue
                return pd.DataFrame()

            if raw_data is not None and not raw_data.empty:
                break
            if attempt + 1 < attempts:
                logger.info(
                    f"Empty response for '{clean_ticker}' (attempt {attempt + 1}/{attempts}); retrying..."
                )

        if raw_data is None or raw_data.empty:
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
                    use_disk_cache=use_disk_cache,
                )
            return pd.DataFrame()

        data = MarketDataFetcher._normalize_ohlcv_df(raw_data, clean_ticker)
        if data.empty:
            if allow_fallback and clean_ticker.upper() != DEFAULT_TICKER:
                return MarketDataFetcher.fetch_data(
                    ticker=DEFAULT_TICKER,
                    period=effective_period,
                    interval=clean_interval,
                    allow_fallback=False,
                    use_cache=use_cache,
                    max_retries=max_retries,
                    use_disk_cache=use_disk_cache,
                )
            return pd.DataFrame()

        data = MarketDataFetcher._attach_cached_currency(data, clean_ticker)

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
