"""Shared pytest fixtures for Stock Vision Predictor tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def mock_ohlcv_dataframe() -> pd.DataFrame:
    """Generates a deterministic 320-period daily OHLCV dataset with a DatetimeIndex."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2024-01-01", periods=320, freq="D")
    base_price = 100.0 + np.cumsum(rng.normal(0.05, 1.0, 320))
    base_price = np.maximum(base_price, 10.0)

    return pd.DataFrame(
        {
            "Open": base_price - 0.5,
            "High": base_price + 1.5,
            "Low": base_price - 1.5,
            "Close": base_price + 0.5,
            "Adj Close": base_price + 0.5,
            "Volume": rng.integers(100_000, 5_000_000, 320),
        },
        index=dates,
    )


@pytest.fixture
def short_ohlcv_dataframe(mock_ohlcv_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Returns 120 rows (enough to bypass <50 guard, too short for EMA200 warm-up)."""
    return mock_ohlcv_dataframe.iloc[:120].copy()


@pytest.fixture
def tiny_ohlcv_dataframe(mock_ohlcv_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Returns 20 rows (below the 50-row minimum)."""
    return mock_ohlcv_dataframe.iloc[:20].copy()
