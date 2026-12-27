"""Unit tests for MarketDataFetcher (offline via mocked yfinance)."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pandas as pd

import src.data.fetcher as fetcher_mod
from src.config import get_annualization_factor, is_crypto_ticker
from src.data.fetcher import MAX_CACHE_ENTRIES, MarketDataFetcher


def test_resolve_period_clamps_intraday_limits():
    """Intraday intervals clamp unsupported long periods to yfinance maximums, including <N>d/mo/y."""
    assert MarketDataFetcher.resolve_period("2y", "1m") == "7d"
    assert MarketDataFetcher.resolve_period("14d", "5m") == "14d"
    assert MarketDataFetcher.resolve_period("3mo", "5m") == "60d"
    assert MarketDataFetcher.resolve_period("10wk", "5m") == "60d"
    assert MarketDataFetcher.resolve_period("2y", "15m") == "60d"
    assert MarketDataFetcher.resolve_period("2y", "30m") == "60d"
    assert MarketDataFetcher.resolve_period("1y", "1h") == "1y"
    assert MarketDataFetcher.resolve_period("5y", "1h") == "730d"
    assert MarketDataFetcher.resolve_period("invalid", "5m") == "60d"
    assert MarketDataFetcher.resolve_period("2y", "1d") == "2y"


def test_resolve_period_normalizes_interval_case_and_whitespace():
    """resolve_period normalizes uppercase/padded intervals before clamping."""
    assert MarketDataFetcher.resolve_period("5y", "1H") == "730d"
    assert MarketDataFetcher.resolve_period("2y", " 1M ") == "7d"
    assert MarketDataFetcher.resolve_period("3mo", " 5M ") == "60d"


def test_is_crypto_ticker_and_annualization_pairs():
    """Crypto pair detection covers common quote currencies and case-insensitive intervals."""
    for sym in ("BTC-USD", "eth-eur", "SOL-GBP", "BTC-USDT", "ETH-USDC", "ADA-BTC"):
        assert is_crypto_ticker(sym) is True
    for sym in ("AAPL", "EURUSD=X", "GC=F", "^GSPC"):
        assert is_crypto_ticker(sym) is False

    assert get_annualization_factor("1H", "BTC-EUR") == 365 * 24
    assert get_annualization_factor("1d", "AAPL") == 252.0


def test_fetch_data_rejects_empty_and_whitespace_tickers():
    """Empty or whitespace-containing multi-ticker strings return empty without calling yfinance."""
    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.download") as mock_dl:
        for bad in ("", "   ", "BTC-USD ETH-USD", "AAPL\tMSFT", "NVDA\nIBM"):
            res = MarketDataFetcher.fetch_data(ticker=bad, period="1y", interval="1d")
            assert res.empty
        assert mock_dl.call_count == 0


def test_fetch_data_rejects_duplicate_columns_after_multiindex_flatten(mock_ohlcv_dataframe):
    """Multi-ticker MultiIndex responses with duplicate level-0 columns are rejected cleanly."""
    MarketDataFetcher.clear_cache()
    df_a = mock_ohlcv_dataframe.copy()
    df_b = mock_ohlcv_dataframe.copy()
    combined = pd.concat({"BTC-USD": df_a, "ETH-USD": df_b}, axis=1)
    # Swap levels so level 0 is OHLCV field name and level 1 is ticker (matches yfinance group_by='column')
    combined.columns = combined.columns.swaplevel(0, 1)

    with patch("src.data.fetcher.yf.download", return_value=combined):
        res = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="1y", interval="1d", use_cache=False)
        assert res.empty


def test_fetch_data_cache_eviction_and_thread_safety(mock_ohlcv_dataframe, monkeypatch):
    """Cache enforces MAX_CACHE_ENTRIES, purges expired entries, and supports concurrent reads/writes."""
    MarketDataFetcher.clear_cache()
    monkeypatch.setattr(fetcher_mod, "MAX_CACHE_ENTRIES", 4)

    with patch("src.data.fetcher.yf.download", return_value=mock_ohlcv_dataframe):
        for i in range(6):
            res = MarketDataFetcher.fetch_data(ticker=f"TICK{i}", period="1y", interval="1d")
            assert not res.empty
        assert len(fetcher_mod._DATA_CACHE) == 4
        # Oldest two entries (TICK0, TICK1) should have been evicted
        assert ("TICK0", "1y", "1d") not in fetcher_mod._DATA_CACHE
        assert ("TICK1", "1y", "1d") not in fetcher_mod._DATA_CACHE
        assert ("TICK5", "1y", "1d") in fetcher_mod._DATA_CACHE

    # Expired entries get purged before adding new entries
    MarketDataFetcher.clear_cache()
    monkeypatch.setattr(fetcher_mod, "MAX_CACHE_ENTRIES", MAX_CACHE_ENTRIES)
    with patch("src.data.fetcher.yf.download", return_value=mock_ohlcv_dataframe):
        fetcher_mod._DATA_CACHE[("STALE", "1y", "1d")] = (-1000.0, mock_ohlcv_dataframe.copy())
        res = MarketDataFetcher.fetch_data(ticker="FRESH", period="1y", interval="1d")
        assert not res.empty
        assert ("STALE", "1y", "1d") not in fetcher_mod._DATA_CACHE

    # Concurrent threads querying and populating cache must succeed without race errors
    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.download", return_value=mock_ohlcv_dataframe):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [
                pool.submit(
                    MarketDataFetcher.fetch_data,
                    ticker=f"SYM{i % 3}",
                    period="1y",
                    interval="1d",
                )
                for i in range(18)
            ]
            results = [f.result() for f in futures]
        assert all(not r.empty for r in results)


def test_fetch_data_max_retries(mock_ohlcv_dataframe):
    """max_retries=0 makes a single call; max_retries>0 retries transient exceptions/empty frames."""
    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.download", side_effect=RuntimeError("transient")) as mock_dl:
        res0 = MarketDataFetcher.fetch_data(ticker="AAPL", use_cache=False, max_retries=0)
        assert res0.empty
        assert mock_dl.call_count == 1

    with patch(
        "src.data.fetcher.yf.download",
        side_effect=[RuntimeError("transient"), pd.DataFrame(), mock_ohlcv_dataframe],
    ) as mock_dl:
        res2 = MarketDataFetcher.fetch_data(ticker="AAPL", use_cache=False, max_retries=2)
        assert not res2.empty
        assert mock_dl.call_count == 3


def test_fetch_data_does_not_silently_fallback_to_btc():
    """Invalid tickers must return an empty DataFrame by default instead of BTC-USD."""
    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.download", return_value=pd.DataFrame()) as mock_dl:
        result = MarketDataFetcher.fetch_data(ticker="INVALIDTICKER", period="1y", interval="1d")
        assert result.empty
        assert mock_dl.call_count == 1


def test_fetch_data_handles_multiindex_missing_adj_close_and_cache(mock_ohlcv_dataframe):
    """MultiIndex columns flatten, missing Adj Close copies Close, and cache avoids repeat calls."""
    MarketDataFetcher.clear_cache()
    df = mock_ohlcv_dataframe.drop(columns=["Adj Close"]).copy()
    df.columns = pd.MultiIndex.from_product([df.columns, ["AAPL"]])

    with patch("src.data.fetcher.yf.download", return_value=df) as mock_dl:
        first = MarketDataFetcher.fetch_data(ticker="AAPL", period="1y", interval="1d")
        second = MarketDataFetcher.fetch_data(ticker="AAPL", period="1y", interval="1d")

        assert mock_dl.call_count == 1
        assert "Adj Close" in first.columns
        assert len(first) == len(second)


def test_fetch_data_handles_exception_and_explicit_fallback(mock_ohlcv_dataframe):
    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.download", side_effect=RuntimeError("network down")):
        assert MarketDataFetcher.fetch_data(ticker="AAPL", use_cache=False).empty

    with patch("src.data.fetcher.yf.download", side_effect=[pd.DataFrame(), mock_ohlcv_dataframe]) as mock_dl:
        res = MarketDataFetcher.fetch_data(
            ticker="BAD", period="1y", interval="1d", allow_fallback=True, use_cache=False
        )
        assert not res.empty
        assert mock_dl.call_count == 2


def test_fetch_data_strips_tz_and_handles_missing_columns(mock_ohlcv_dataframe):
    """Timezone-aware DatetimeIndex is localized to None; missing required columns return empty or fallback."""
    MarketDataFetcher.clear_cache()
    tz_df = mock_ohlcv_dataframe.copy()
    tz_df.index = tz_df.index.tz_localize("UTC")

    with patch("src.data.fetcher.yf.download", return_value=tz_df):
        out = MarketDataFetcher.fetch_data(ticker="AAPL", period="1y", interval="1d", use_cache=False)
        assert isinstance(out.index, pd.DatetimeIndex)
        assert out.index.tz is None

    incomplete = mock_ohlcv_dataframe.drop(columns=["Volume"]).copy()
    with patch("src.data.fetcher.yf.download", return_value=incomplete):
        assert MarketDataFetcher.fetch_data(ticker="BAD", use_cache=False).empty

    with patch("src.data.fetcher.yf.download", side_effect=[incomplete, mock_ohlcv_dataframe]) as mock_dl:
        fb = MarketDataFetcher.fetch_data(
            ticker="BAD", allow_fallback=True, use_cache=False
        )
        assert not fb.empty
        assert mock_dl.call_count == 2
