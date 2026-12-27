"""Unit tests for ensemble consensus gating and WalkForwardValidator."""

import pandas as pd
import pytest

from src.backtester.walk_forward import WalkForwardValidator
from src.config import FEATURE_SCHEMA_V2
from src.data.indicators import TechnicalIndicatorEngine
from src.models.consensus import evaluate_consensus


def _traj(last: float, end: float):
    return {
        "last_observed_price": last,
        "forecast_prices": [last + (end - last) * (i / 14.0) for i in range(1, 15)],
    }


def test_consensus_aligned_partial_and_mixed_cases():
    assert evaluate_consensus({"signal_label": "BUY"}, _traj(100.0, 105.0))["status"] == "ALIGNED"
    assert evaluate_consensus({"signal_label": "SELL"}, _traj(100.0, 95.0))["status"] == "ALIGNED"
    assert (
        evaluate_consensus({"signal_label": "NEUTRAL / HOLD"}, _traj(100.0, 100.1))["status"]
        == "ALIGNED"
    )
    assert evaluate_consensus({"signal_label": "BUY"}, _traj(100.0, 100.1))["status"] == "PARTIAL"
    assert (
        evaluate_consensus({"signal_label": "STRONG BUY"}, _traj(100.0, 92.0))["status"] == "MIXED"
    )
    assert evaluate_consensus({"signal_label": "SELL"}, _traj(100.0, 108.0))["status"] == "MIXED"


def test_walk_forward_validator_runs_chronological_folds(mock_ohlcv_dataframe):
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    validator = WalkForwardValidator(n_splits=3, feature_schema=FEATURE_SCHEMA_V2)
    result = validator.run(proc, ticker="AAPL", interval="1d")

    assert result["summary"]["n_splits"] == 3
    assert result["summary"]["feature_schema"] == FEATURE_SCHEMA_V2
    assert len(result["folds"]) == 3
    curve = result["combined_curve"]
    assert isinstance(curve, pd.DataFrame) and not curve.empty
    assert "Portfolio_Value" in curve.columns and "Drawdown_Pct" in curve.columns


def test_walk_forward_rejects_invalid_splits_and_tiny_frames(mock_ohlcv_dataframe):
    with pytest.raises(ValueError):
        WalkForwardValidator(n_splits=1)
    with pytest.raises(ValueError):
        WalkForwardValidator(n_splits=3).run(mock_ohlcv_dataframe.iloc[:20])

    # Purge-gap minimum-row guard: min_train - 2*forward_periods < 20
    tiny_for_fwd = mock_ohlcv_dataframe.iloc[:80].copy()
    with pytest.raises(ValueError, match="purge gap"):
        WalkForwardValidator(n_splits=2, forward_periods=10).run(tiny_for_fwd)

    # Fold size < 10 guard when n_splits is large relative to rows (195 rows -> fold_size=9)
    with pytest.raises(ValueError, match="Each test fold"):
        WalkForwardValidator(n_splits=11, forward_periods=2).run(mock_ohlcv_dataframe.iloc[:195])


def test_walk_forward_rejects_invalid_forward_periods_and_sorts_unsorted_df(mock_ohlcv_dataframe):
    """forward_periods < 1 raises ValueError; unsorted DataFrames are sorted monotonically."""
    for bad_fp in (0, -3):
        with pytest.raises(ValueError, match="forward_periods"):
            WalkForwardValidator(n_splits=2, forward_periods=bad_fp)

    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    shuffled = proc.sample(frac=1.0, random_state=42)
    assert not shuffled.index.is_monotonic_increasing

    v1 = WalkForwardValidator(n_splits=3, feature_schema=FEATURE_SCHEMA_V2, forward_periods=5)
    res_sorted = v1.run(proc, ticker="AAPL", interval="1d")
    res_unsorted = v1.run(shuffled, ticker="AAPL", interval="1d")

    assert res_unsorted["summary"] == res_sorted["summary"]
    assert res_unsorted["folds"] == res_sorted["folds"]
