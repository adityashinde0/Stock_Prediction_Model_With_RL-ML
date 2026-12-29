"""Unit tests for M1: Config v4_context, full-history fetcher, disk cache, adaptive warmup, and causal shock/news alignment."""

import json
import math
import time
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from src.config import (
    CONTEXT_FEATURE_COLS,
    FEATURE_COLS,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_V3,
    FEATURE_SCHEMA_V4,
    REGIME_FEATURE_COLS,
    SQLITE_DB_PATH,
    STATIONARY_FEATURE_COLS,
    get_exchange_close_cutoff_utc,
    get_feature_cols,
    get_full_history_period,
    get_recommended_period,
)
from src.data.anomaly_detector import (
    SHOCK_FEATURE_COLS,
    compute_causal_shock_features,
    summarize_historical_shocks,
)
from src.data.fetcher import MarketDataFetcher
from src.data.indicators import TechnicalIndicatorEngine


def test_config_v4_schema_periods_and_exchange_cutoffs():
    """Preserves v1-v3 schemas and recommended periods while adding v4_context and cutoffs."""
    assert len(FEATURE_COLS) == 21
    assert len(STATIONARY_FEATURE_COLS) == 20
    assert len(REGIME_FEATURE_COLS) == 28
    assert len(CONTEXT_FEATURE_COLS) == 35
    assert FEATURE_SCHEMA_V4 == "v4_context"
    assert get_feature_cols(FEATURE_SCHEMA_V1) == FEATURE_COLS
    assert get_feature_cols(FEATURE_SCHEMA_V2) == STATIONARY_FEATURE_COLS
    assert get_feature_cols(FEATURE_SCHEMA_V3) == REGIME_FEATURE_COLS
    assert get_feature_cols(FEATURE_SCHEMA_V4) == CONTEXT_FEATURE_COLS

    assert get_recommended_period("1d") == "2y"
    assert get_recommended_period("1wk") == "10y"
    assert get_recommended_period("1mo") == "max"
    assert get_recommended_period("1h") == "730d"

    assert get_full_history_period("1d") == "max"
    assert get_full_history_period("1wk") == "max"
    assert get_full_history_period("1mo") == "max"
    assert get_full_history_period("1m") == "7d"
    assert get_full_history_period("5m") == "60d"
    assert get_full_history_period("1h") == "730d"

    assert get_exchange_close_cutoff_utc("7203.T") == "06:00:00"
    assert get_exchange_close_cutoff_utc("0700.HK") == "08:00:00"
    assert get_exchange_close_cutoff_utc("RELIANCE.NS") == "10:00:00"
    assert get_exchange_close_cutoff_utc("AZN.L") == "16:30:00"
    assert get_exchange_close_cutoff_utc("SAP.DE") == "16:30:00"
    assert get_exchange_close_cutoff_utc("AAPL") == "21:00:00"
    assert get_exchange_close_cutoff_utc("BTC-USD") == "23:59:59"
    assert str(SQLITE_DB_PATH).endswith("stockpred.db")


def test_fetcher_international_ticker_validation_and_metadata():
    """Supports international suffixes, FX, crypto, indices, commodities; rejects unsafe strings."""
    MarketDataFetcher.clear_cache()

    valid_symbols = [
        "AAPL", "RELIANCE.NS", "TCS.BO", "AZN.L", "7203.T", "SAP.DE", "MC.PA",
        "0700.HK", "RY.TO", "BHP.AX", "600519.SS", "000001.SZ", "NESN.SW",
        "005930.KS", "D05.SI", "BTC-USD", "ETH-EUR", "SOL-USDT", "EURUSD=X",
        "^GSPC", "GC=F",
    ]
    for sym in valid_symbols:
        assert MarketDataFetcher._validate_ticker(sym) == sym

    invalid_symbols = [
        "", "   ", "AAPL MSFT", "BTC-USD\nETH-USD", "<script>alert(1)</script>",
        "AAPL;DROP", "AAPL..NS", "AAPL.", "BAD\x00SYM",
    ]
    for bad in invalid_symbols:
        assert MarketDataFetcher._validate_ticker(bad) == ""

    fake_ticker = SimpleNamespace(
        fast_info={"currency": "inr"},
        info={"shortName": "Reliance Industries Limited"},
    )
    with patch("src.data.fetcher.yf.Ticker", return_value=fake_ticker) as mock_t:
        meta1 = MarketDataFetcher.get_ticker_metadata("RELIANCE.NS")
        meta2 = MarketDataFetcher.get_ticker_metadata("RELIANCE.NS")
        assert mock_t.call_count == 1
        assert meta1["currency"] == "INR"
        assert meta1["shortName"] == "Reliance Industries Limited"
        assert meta2 == meta1

    MarketDataFetcher.clear_cache()
    with patch("src.data.fetcher.yf.Ticker", side_effect=RuntimeError("offline")):
        fb = MarketDataFetcher.get_ticker_metadata("7203.T")
        assert fb["currency"] == "USD"
        assert fb["shortName"] == "7203"


def test_fetch_full_history_fallback_retries_and_currency_attrs(mock_ohlcv_dataframe, tmp_path):
    """fetch_full_history uses period='max', falls back to Ticker.history when <200 rows, and attaches currency."""
    MarketDataFetcher.clear_cache()
    short_df = mock_ohlcv_dataframe.iloc[:40].copy()
    full_df = mock_ohlcv_dataframe.copy()

    fake_ticker = SimpleNamespace(
        history=lambda **kwargs: full_df,
        fast_info={"currency": "JPY"},
        info={"shortName": "Toyota Motor"},
    )

    with patch("src.data.fetcher.yf.download", return_value=short_df) as mock_dl, patch(
        "src.data.fetcher.yf.Ticker", return_value=fake_ticker
    ), patch("src.data.fetcher.time.sleep"):
        out = MarketDataFetcher.fetch_full_history(
            ticker="7203.T",
            interval="1d",
            use_disk_cache=True,
            cache_dir=tmp_path,
            max_retries=2,
        )
        assert mock_dl.call_args.kwargs["period"] == "max"
        assert len(out) == len(full_df)
        assert out.attrs["currency"] == "JPY"
        assert out.attrs["short_name"] == "Toyota Motor"

    # Retry resilience on transient errors
    MarketDataFetcher.clear_cache()
    with patch(
        "src.data.fetcher.yf.download",
        side_effect=[RuntimeError("rate limit"), pd.DataFrame(), full_df],
    ) as mock_dl, patch("src.data.fetcher.yf.Ticker", return_value=fake_ticker), patch(
        "src.data.fetcher.time.sleep"
    ):
        out_retry = MarketDataFetcher.fetch_full_history(
            ticker="AAPL",
            interval="1d",
            use_disk_cache=False,
            max_retries=2,
        )
        assert mock_dl.call_count == 3
        assert len(out_retry) == len(full_df)


def test_fetch_full_history_disk_cache_incremental_and_split_mismatch(mock_ohlcv_dataframe, tmp_path):
    """Disk cache serves fresh hits, merges matching deltas, and invalidates on >1e-4 split mismatch."""
    MarketDataFetcher.clear_cache()
    base_df = mock_ohlcv_dataframe.iloc[:280].copy()
    fake_ticker = SimpleNamespace(
        history=lambda **kwargs: pd.DataFrame(),
        fast_info={"currency": "EUR"},
        info={"shortName": "SAP SE"},
    )

    with patch("src.data.fetcher.yf.download", return_value=base_df) as mock_dl, patch(
        "src.data.fetcher.yf.Ticker", return_value=fake_ticker
    ):
        first = MarketDataFetcher.fetch_full_history(
            ticker="SAP.DE", interval="1d", use_disk_cache=True, cache_dir=tmp_path
        )
        assert mock_dl.call_count == 1
        assert len(first) == 280

        # Fresh cache hit: no download call
        second = MarketDataFetcher.fetch_full_history(
            ticker="SAP.DE", interval="1d", use_disk_cache=True, cache_dir=tmp_path
        )
        assert mock_dl.call_count == 1
        assert len(second) == 280

    # Expire cache metadata to force incremental delta fetch with matching overlap
    meta_path = tmp_path / "SAP.DE__1d.meta.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data["fetched_at"] = time.time() - (7 * 3600)
    meta_path.write_text(json.dumps(meta_data), encoding="utf-8")

    delta_matching = mock_ohlcv_dataframe.iloc[275:300].copy()
    with patch("src.data.fetcher.yf.download", return_value=delta_matching) as mock_dl, patch(
        "src.data.fetcher.yf.Ticker", return_value=fake_ticker
    ):
        merged = MarketDataFetcher.fetch_full_history(
            ticker="SAP.DE", interval="1d", use_disk_cache=True, cache_dir=tmp_path
        )
        assert mock_dl.call_count == 1
        assert "start" in mock_dl.call_args.kwargs
        assert len(merged) == 300

    # Expire cache again and simulate a 2-for-1 stock split (>1e-4 overlap mismatch)
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data["fetched_at"] = time.time() - (7 * 3600)
    meta_path.write_text(json.dumps(meta_data), encoding="utf-8")

    split_delta = mock_ohlcv_dataframe.iloc[295:310].copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        split_delta[col] = split_delta[col] * 0.5

    split_full = mock_ohlcv_dataframe.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        split_full[col] = split_full[col] * 0.5

    with patch(
        "src.data.fetcher.yf.download", side_effect=[split_delta, split_full]
    ) as mock_dl, patch("src.data.fetcher.yf.Ticker", return_value=fake_ticker):
        refetched = MarketDataFetcher.fetch_full_history(
            ticker="SAP.DE", interval="1d", use_disk_cache=True, cache_dir=tmp_path
        )
        assert mock_dl.call_count == 2
        assert mock_dl.call_args_list[1].kwargs["period"] == "max"
        assert len(refetched) == len(split_full)
        assert refetched["Adj Close"].iloc[0] == pytest.approx(split_full["Adj Close"].iloc[0])


def test_causal_shock_features_zero_lookahead_open_zero_guard_and_summary(mock_ohlcv_dataframe):
    """Shock features are strictly causal, guard Open==0 bars, handle zero-volume, and summarize shocks."""
    df = mock_ohlcv_dataframe.copy()
    # Inject legacy Open == 0 bars (must produce Gap_Shock == 0.0)
    df.iloc[30, df.columns.get_loc("Open")] = 0.0
    # Inject a massive negative gap + volume surge at bar 100 (sustained post-shock level)
    prev_close = float(df.iloc[99]["Close"])
    df.iloc[100, df.columns.get_loc("Open")] = prev_close * 0.80
    df.iloc[100, df.columns.get_loc("Close")] = prev_close * 0.78
    df.iloc[100, df.columns.get_loc("Adj Close")] = prev_close * 0.78
    df.iloc[100, df.columns.get_loc("Low")] = prev_close * 0.77
    df.iloc[100, df.columns.get_loc("Volume")] = int(df["Volume"].iloc[80:100].mean() * 12)
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        df.iloc[101:, df.columns.get_loc(col)] = df.iloc[101:, df.columns.get_loc(col)] * 0.78

    shocks_base = compute_causal_shock_features(df)
    assert list(shocks_base.columns) == SHOCK_FEATURE_COLS
    assert shocks_base["Gap_Shock"].iloc[30] == 0.0
    assert shocks_base["Gap_Shock"].iloc[100] == pytest.approx(-0.20, abs=1e-4)
    assert shocks_base["Event_Shock_Score"].iloc[100] < -2.5
    assert shocks_base["Days_Since_Shock"].iloc[100] == pytest.approx(1.0)
    assert shocks_base["Days_Since_Shock"].iloc[110] <= math.exp(-1.0) + 1e-9

    # Future perturbation after bar 120 must NOT alter features at <= 120
    df_future_mut = df.copy()
    df_future_mut.iloc[150:, df_future_mut.columns.get_loc("Close")] *= 3.0
    df_future_mut.iloc[150:, df_future_mut.columns.get_loc("Adj Close")] *= 3.0
    shocks_mut = compute_causal_shock_features(df_future_mut)
    pd.testing.assert_frame_equal(shocks_base.iloc[:121], shocks_mut.iloc[:121])

    # Zero-volume CFD safety
    zero_vol = df.copy()
    zero_vol["Volume"] = 0.0
    shocks_zv = compute_causal_shock_features(zero_vol)
    assert (shocks_zv["Volume_Shock_ZScore_20"] == 0.0).all()

    summary = summarize_historical_shocks(df, top_k=3)
    assert len(summary) >= 1
    assert summary[0]["date"] == df.index[100].strftime("%Y-%m-%d")
    assert summary[0]["driver_tag"] == "GAP_DOWN_SELLOFF"
    assert summary[0]["gap_pct"] < -15.0


def test_adaptive_warmup_and_exchange_aware_causal_news_alignment(
    mock_ohlcv_dataframe, short_ohlcv_dataframe, tiny_ohlcv_dataframe
):
    """Preserves default <200 empty behavior while adaptive_warmup=True supports 60..199 rows & causal news."""
    # Default adaptive_warmup=False preserved
    assert TechnicalIndicatorEngine.add_all_indicators(short_ohlcv_dataframe).empty
    assert TechnicalIndicatorEngine.add_all_indicators(tiny_ohlcv_dataframe, adaptive_warmup=True).empty

    # 80-row short IPO with adaptive_warmup=True
    ipo_80 = mock_ohlcv_dataframe.iloc[:80].copy()
    proc_80 = TechnicalIndicatorEngine.add_all_indicators(
        ipo_80, interval="1d", ticker="NEWIPO", adaptive_warmup=True
    )
    assert not proc_80.empty
    assert proc_80.attrs["warmup_mode"] == "adaptive_35"
    assert len(proc_80) == 46
    assert (proc_80["EMA21_50_ratio"].abs() > 0).any()
    assert (proc_80["EMA50_200_ratio"].abs() > 0).any()
    for col in CONTEXT_FEATURE_COLS:
        assert col in proc_80.columns
    assert proc_80[CONTEXT_FEATURE_COLS].isna().sum().sum() == 0
    assert (proc_80["News_Sentiment_Score"] == 0.0).all()
    assert (proc_80["News_Coverage_Count"] == 0.0).all()

    # Exchange-aware causal news alignment: bar at 2024-10-15
    target_bar = mock_ohlcv_dataframe.index[290]
    day_str = target_bar.strftime("%Y-%m-%d")
    news_df = pd.DataFrame(
        [
            # Published at 10:05 UTC: AFTER NSE close (10:00Z), BEFORE US close (21:00Z)
            {"published_at": f"{day_str}T10:05:00Z", "sentiment_score": 0.8},
            # Published 10 days earlier (outside 7-day window)
            {
                "published_at": (target_bar - pd.Timedelta(days=10)).strftime("%Y-%m-%dT09:00:00Z"),
                "sentiment_score": -0.9,
            },
        ]
    )

    nse_proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="RELIANCE.NS", news_df=news_df
    )
    us_proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL", news_df=news_df
    )

    # On target_bar, NSE must NOT leak the 10:05Z article, whereas AAPL includes it
    assert nse_proc.loc[target_bar, "News_Coverage_Count"] == 0.0
    assert nse_proc.loc[target_bar, "News_Sentiment_Score"] == 0.0
    assert us_proc.loc[target_bar, "News_Coverage_Count"] == pytest.approx(math.log1p(1.0))
    assert us_proc.loc[target_bar, "News_Sentiment_Score"] > 0.5

    # Next trading day for NSE DOES see the 10:05Z article
    next_bar = mock_ohlcv_dataframe.index[291]
    assert nse_proc.loc[next_bar, "News_Coverage_Count"] == pytest.approx(math.log1p(1.0))

    # live_as_of on the last bar includes <= live_as_of and excludes > live_as_of
    last_bar = mock_ohlcv_dataframe.index[-1]
    last_day = last_bar.strftime("%Y-%m-%d")
    live_news = pd.DataFrame(
        [
            {"published_at": f"{last_day}T12:00:00Z", "sentiment_score": -0.6},
            {"published_at": f"{last_day}T14:00:00Z", "sentiment_score": 0.9},
        ]
    )
    live_proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe,
        interval="1d",
        ticker="AAPL",
        news_df=live_news,
        live_as_of=f"{last_day}T13:00:00Z",
    )
    assert live_proc.loc[last_bar, "News_Coverage_Count"] == pytest.approx(math.log1p(1.0))
    assert live_proc.loc[last_bar, "News_Sentiment_Score"] < 0.0
