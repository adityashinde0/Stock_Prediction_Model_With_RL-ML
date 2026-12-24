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
