"""Unit tests for MarketDataFetcher (offline via mocked yfinance)."""

from unittest.mock import patch

import pandas as pd

from src.data.fetcher import MarketDataFetcher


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
