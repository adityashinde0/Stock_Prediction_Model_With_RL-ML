"""Unit tests for the TechnicalIndicatorEngine feature pipeline."""

import pandas as pd

from src.config import FEATURE_COLS
from src.data.indicators import TechnicalIndicatorEngine


def test_indicator_engineering_all_21_features_and_index(mock_ohlcv_dataframe):
    """Ensures all 21 features are generated, NaNs removed, and DatetimeIndex preserved."""
    processed = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )

    for col in FEATURE_COLS:
        assert col in processed.columns, f"Missing feature column: {col}"

    assert isinstance(processed.index, pd.DatetimeIndex)
    assert processed.index[-1] == mock_ohlcv_dataframe.index[-1]
    assert len(processed) <= len(mock_ohlcv_dataframe) - 199
    assert processed.isna().sum().sum() == 0


def test_indicator_short_and_tiny_frames_return_empty(
    short_ohlcv_dataframe, tiny_ohlcv_dataframe
):
    """Frames below EMA200 warm-up should cleanly return an empty DataFrame."""
    assert TechnicalIndicatorEngine.add_all_indicators(tiny_ohlcv_dataframe).empty
    assert TechnicalIndicatorEngine.add_all_indicators(short_ohlcv_dataframe).empty
    assert TechnicalIndicatorEngine.add_all_indicators(pd.DataFrame()).empty


def test_indicator_handles_zero_volume_cfd_data(mock_ohlcv_dataframe):
    """Zero-volume CFD feeds (e.g., GOLD/USOIL) produce valid rows with flat OBV=0."""
    cfd_df = mock_ohlcv_dataframe.copy()
    cfd_df["Volume"] = 0
    processed = TechnicalIndicatorEngine.add_all_indicators(cfd_df, interval="1d", ticker="GC=F")

    assert not processed.empty
    assert (processed["OBV"] == 0).all()
    assert processed.isna().sum().sum() == 0


def test_realized_vol_differs_for_crypto_vs_equity(mock_ohlcv_dataframe):
    """Crypto annualization (365) scales realized volatility higher than equities (252)."""
    eq = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    cr = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="BTC-USD"
    )
    assert cr["RealizedVol"].iloc[-1] > eq["RealizedVol"].iloc[-1]


def test_v2_stationary_features_are_scale_invariant(mock_ohlcv_dataframe):
    """Multiplying OHLCV prices by 100x must leave v2_stationary features unchanged."""
    from src.config import STATIONARY_FEATURE_COLS

    base = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    scaled_raw = mock_ohlcv_dataframe.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        scaled_raw[col] = scaled_raw[col] * 100.0
    scaled = TechnicalIndicatorEngine.add_all_indicators(
        scaled_raw, interval="1d", ticker="AAPL"
    )

    for col in STATIONARY_FEATURE_COLS:
        assert col in base.columns
        diff = (base[col] - scaled[col]).abs().max()
        assert diff < 1e-6, f"Feature {col} is not scale-invariant (max diff={diff})"


def test_indicator_date_column_and_noindex_fallbacks(mock_ohlcv_dataframe):
    """Supports a 'Date' column and safely zero-fills cyclical features without timestamps."""
    with_col = mock_ohlcv_dataframe.reset_index().rename(columns={"index": "Date"})
    out_col = TechnicalIndicatorEngine.add_all_indicators(with_col)
    assert not out_col.empty
    assert out_col["Month_sin"].abs().max() > 0

    no_dt = mock_ohlcv_dataframe.reset_index(drop=True)
    out_no_dt = TechnicalIndicatorEngine.add_all_indicators(no_dt)
    assert not out_no_dt.empty
    assert (out_no_dt["DayOfWeek_sin"] == 0.0).all()


def test_indicator_handles_missing_volume_and_adj_close_columns(mock_ohlcv_dataframe):
    """Missing Volume defaults to 0.0 (flat OBV/OBV_zscore) and missing Adj Close copies Close."""
    no_vol_df = mock_ohlcv_dataframe.drop(columns=["Volume", "Adj Close"]).copy()
    processed = TechnicalIndicatorEngine.add_all_indicators(no_vol_df, interval="1d", ticker="EURUSD=X")

    assert not processed.empty
    assert "Adj Close" in processed.columns
    assert (processed["OBV"] == 0.0).all()
    assert (processed["OBV_zscore"] == 0.0).all()
    assert processed.isna().sum().sum() == 0


def test_indicator_missing_ohlc_raises_value_error(mock_ohlcv_dataframe):
    """Missing required High, Low, or Close columns raise a descriptive ValueError."""
    import pytest

    for missing_col in ("High", "Low", "Close"):
        bad_df = mock_ohlcv_dataframe.drop(columns=[missing_col]).copy()
        with pytest.raises(ValueError, match=missing_col):
            TechnicalIndicatorEngine.add_all_indicators(bad_df)


def test_indicator_sorts_unsorted_index_monotonically(mock_ohlcv_dataframe):
    """Unsorted input frames are sorted ascending by index before indicator calculation."""
    expected = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    shuffled = mock_ohlcv_dataframe.sample(frac=1.0, random_state=7)
    assert not shuffled.index.is_monotonic_increasing

    actual = TechnicalIndicatorEngine.add_all_indicators(
        shuffled, interval="1d", ticker="AAPL"
    )
    assert actual.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(actual, expected, check_freq=False)


def test_indicator_generates_all_28_engineered_columns(mock_ohlcv_dataframe):
    """Verifies all 28 engineered columns covering v1_raw and v2_stationary schemas."""
    from src.config import STATIONARY_FEATURE_COLS

    processed = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    engineered = set(FEATURE_COLS) | set(STATIONARY_FEATURE_COLS)
    assert len(engineered) == 28
    for col in engineered:
        assert col in processed.columns, f"Missing engineered column: {col}"
    assert processed[sorted(engineered)].isna().sum().sum() == 0


def test_news_alignment_works_with_microsecond_datetimes(mock_ohlcv_dataframe):
    """Simulates pandas 3.0 datetime64[us, UTC] resolution so epoch math never breaks."""
    import numpy as np

    raw = mock_ohlcv_dataframe.copy()
    last_day = raw.index[-1]
    pub_ts = pd.Timestamp(last_day).tz_localize("UTC") + pd.Timedelta(hours=12)
    news_df = pd.DataFrame(
        {
            "published_at": pd.Series([pub_ts]).astype("datetime64[us, UTC]"),
            "sentiment_score": [0.75],
        }
    )
    us_index = raw.index.astype("datetime64[us]")
    sent, cov = TechnicalIndicatorEngine._align_causal_news_features(
        us_index, interval="1d", ticker="AAPL", news_df=news_df
    )
    assert cov[-1] > 0.0
    assert np.isclose(sent[-1], 0.75, atol=1e-6)

    # Intraday path + live_as_of override with [us, UTC] index
    sent_i, cov_i = TechnicalIndicatorEngine._align_causal_news_features(
        us_index,
        interval="1h",
        ticker="AAPL",
        news_df=news_df,
        live_as_of=pub_ts + pd.Timedelta(minutes=30),
    )
    assert cov_i[-1] > 0.0
    assert np.isclose(sent_i[-1], 0.75, atol=1e-6)
