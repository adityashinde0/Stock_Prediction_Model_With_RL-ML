"""Unit tests for prediction-quality upgrades: v3_regime features, triple-barrier labeling,
sample weighting, calibration, abstention gating, quantile GB forecaster, and realistic backtesting."""

import numpy as np
import pandas as pd

from src.backtester.metrics import StrategyBacktester
from src.backtester.walk_forward import WalkForwardValidator
from src.config import FEATURE_SCHEMA_V3, get_feature_cols
from src.data.indicators import TechnicalIndicatorEngine
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.signal_classifier import SignalClassifier


def test_v3_regime_features_finite_and_zero_volume_safe(mock_ohlcv_dataframe):
    """v3_regime produces 28 finite features even when volume is all zeros (CFD feeds)."""
    zero_vol_df = mock_ohlcv_dataframe.copy()
    zero_vol_df["Volume"] = 0.0

    proc = TechnicalIndicatorEngine.add_all_indicators(zero_vol_df, interval="1d", ticker="EURUSD=X")
    v3_cols = get_feature_cols(FEATURE_SCHEMA_V3)
    assert len(v3_cols) == 28
    assert not proc.empty
    for col in v3_cols:
        assert col in proc.columns, f"Missing v3 feature {col}"
        assert np.isfinite(proc[col].to_numpy(dtype=float)).all(), f"Non-finite values in {col}"
    assert (proc["Vol_Ratio_20"] == 1.0).all()


def test_triple_barrier_labels_detect_upper_and_lower_hits():
    """Triple-barrier labeling maps upper TP hits to 4, lower SL hits to 0, and leaves tail NaN."""
    dates = pd.date_range("2025-01-01", periods=15, freq="D")
    closes = np.full(15, 100.0)
    highs = np.full(15, 100.5)
    lows = np.full(15, 99.5)
    # Bar 2 hits upper barrier on bar 3
    highs[3] = 108.0
    # Bar 6 hits lower barrier on bar 7
    lows[7] = 92.0

    df = pd.DataFrame(
        {
            "Open": closes,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Adj Close": closes,
            "ATR_norm": np.full(15, 0.02),
        },
        index=dates,
    )
    labels = SignalClassifier.compute_triple_barrier_labels(
        df, forward_periods=3, tp_atr_mult=1.5, sl_atr_mult=1.5
    )
    assert labels.iloc[2] == 4.0
    assert labels.iloc[6] == 0.0
    assert labels.iloc[-3:].isna().all()


def test_sample_weights_mean_one_and_penalize_overlap():
    """Overlap uniqueness weights stay positive, normalized to mean 1.0, and handle short arrays."""
    w = SignalClassifier.compute_sample_weights(100, forward_periods=5)
    assert w.shape == (100,)
    assert np.all(w > 0)
    assert np.isclose(np.mean(w), 1.0)
    assert SignalClassifier.compute_sample_weights(0, forward_periods=5).size == 0


def test_classifier_triple_barrier_calibration_and_abstention_gate(mock_ohlcv_dataframe, tmp_path):
    """Triple-barrier + hist_gb + calibration trains cleanly, saves/loads, and abstains below threshold."""
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    model_path = tmp_path / "clf_v3.pkl"
    clf = SignalClassifier(
        model_path=model_path,
        feature_schema=FEATURE_SCHEMA_V3,
        labeling_mode="triple_barrier",
        backend="hist_gb",
        calibrate=True,
        min_confidence_pct=99.0,  # forces abstention to NEUTRAL / HOLD
    )
    res = clf.train(proc, forward_periods=5, ticker="AAPL", interval="1d", save=True)
    meta = res["metadata"]
    assert meta["model_type"] == "hist_gb"
    assert meta["labeling_mode"] == "triple_barrier"
    assert "oos_balanced_accuracy" in meta
    assert 0.25 <= meta["temperature"] <= 5.0

    # Reload verifies persistence of labeling_mode, temperature, and abstention gate
    reloaded = SignalClassifier(model_path=model_path, feature_schema=FEATURE_SCHEMA_V3)
    assert reloaded.load_model() is True
    assert reloaded.labeling_mode == "triple_barrier"
    assert reloaded.min_confidence_pct == 99.0

    pred = reloaded.predict_signal(proc)
    assert pred["signal_class"] == 2
    assert pred["signal_label"] == "NEUTRAL / HOLD"

    series = reloaded.predict_series(proc.tail(10))
    assert (series == 2).all()


def test_quantile_gb_forecaster_monotonic_bounds_and_persistence(mock_ohlcv_dataframe, tmp_path):
    """Quantile GB forecaster produces non-crossing intervals and persists with SHA-256."""
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    model_path = tmp_path / "fc_v3.pth"
    fc = PriceTrajectoryForecaster(
        forecast_horizon=7,
        model_path=model_path,
        feature_schema=FEATURE_SCHEMA_V3,
        backend="quantile_gb",
        normalize_targets=True,
    )
    metrics = fc.train(proc, ticker="AAPL", interval="1d", save=True)
    assert metrics["backend"] == "quantile_gb"
    assert metrics["normalize_targets"] is True
    assert metrics["oos_coverage_pct"] is not None

    reloaded = PriceTrajectoryForecaster(
        forecast_horizon=7,
        model_path=model_path,
        feature_schema=FEATURE_SCHEMA_V3,
    )
    assert reloaded.load_model() is True
    assert reloaded._backend == "quantile_gb"

    traj = reloaded.forecast_trajectory(proc, interval="1d")
    assert len(traj["forecast_prices"]) == 7
    for lo, mid, hi in zip(traj["lower_bounds"], traj["forecast_prices"], traj["upper_bounds"]):
        assert lo <= mid <= hi


def test_backtester_next_open_execution_and_slippage():
    """next_open fills on the following bar's Open and slippage strictly lowers returns."""
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {
            "Open": [100.0, 110.0, 112.0, 115.0, 120.0],
            "Adj Close": [100.0, 111.0, 113.0, 116.0, 118.0],
            "Signal": [3, 2, 2, 1, 2],
        },
        index=dates,
    )
    bt_no_slip = StrategyBacktester(initial_capital=10000.0, fee=0.0, slippage=0.0, execution="next_open")
    bt_slip = StrategyBacktester(initial_capital=10000.0, fee=0.0, slippage=0.01, execution="next_open")

    res_no_slip = bt_no_slip.run_backtest(df, signal_column="Signal")
    res_slip = bt_slip.run_backtest(df, signal_column="Signal")

    # Entered at bar 1 Open (110.0), exited at bar 4 Open (120.0) -> 10000 * 120/110
    expected_final = 10000.0 * (120.0 / 110.0)
    assert np.isclose(res_no_slip["final_portfolio_value"], expected_final, atol=0.05)
    assert res_no_slip["total_trades"] == 1
    assert res_slip["final_portfolio_value"] < res_no_slip["final_portfolio_value"]


def test_walk_forward_reports_baselines_with_v3_and_next_open(mock_ohlcv_dataframe):
    """WalkForwardValidator exposes EMA baseline comparison and realistic execution fields."""
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    wf = WalkForwardValidator(
        n_splits=3,
        feature_schema=FEATURE_SCHEMA_V3,
        forward_periods=5,
        slippage=0.0005,
        execution="next_open",
        labeling_mode="triple_barrier",
        calibrate=True,
        clf_backend="hist_gb",
    )
    report = wf.run(proc, ticker="AAPL", interval="1d")
    summary = report["summary"]
    assert summary["feature_schema"] == FEATURE_SCHEMA_V3
    assert summary["labeling_mode"] == "triple_barrier"
    assert summary["execution"] == "next_open"
    assert "ema_crossover_return_pct" in summary
    assert "ema_crossover_sharpe_ratio" in summary
    assert isinstance(summary["beats_buy_and_hold"], bool)
    assert isinstance(summary["beats_ema_baseline"], bool)
