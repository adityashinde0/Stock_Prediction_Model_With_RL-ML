"""Unit tests for StrategyBacktester and AccuracyEvaluator."""

import numpy as np
import pandas as pd
import pytest

from src.backtester.accuracy import AccuracyEvaluator
from src.backtester.metrics import StrategyBacktester


def test_backtester_computes_extended_metrics():
    """Verifies returns, trade counts, win rate, Sortino, and profit factor."""
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "Adj Close": [100.0, 110.0, 120.0, 115.0, 105.0, 125.0],
            "Signal": [3, 2, 0, np.nan, 4, 0],
        },
        index=dates,
    )
    res, curve = StrategyBacktester(initial_capital=10000.0, fee=0.001).run_backtest(
        df, signal_column="Signal", interval="1d", ticker="AAPL", return_curve=True
    )
    assert res["total_trades"] == 2
    assert res["win_rate_pct"] == 100.0
    assert res["strategy_total_return_pct"] > 0
    assert "sortino_ratio" in res
    assert "profit_factor" in res
    assert "Drawdown_Pct" in curve.columns
    assert len(curve) == len(df)


def test_backtester_rejects_empty_or_missing_column():
    bt = StrategyBacktester()
    with pytest.raises(ValueError):
        bt.run_backtest(pd.DataFrame())
    with pytest.raises(ValueError):
        bt.run_backtest(pd.DataFrame({"Adj Close": [1.0, 2.0]}), signal_column="Missing")


def test_accuracy_evaluator_handles_zeros_and_mismatches():
    """MAPE must not explode on zero actuals, and mismatched lengths return zeros."""
    res = AccuracyEvaluator.evaluate_forecast([0.0, 10.0, 12.0], [1.0, 11.0, 13.0])
    assert np.isfinite(res["rmse"])
    assert np.isfinite(res["mape"])
    assert res["directional_accuracy"] == 100.0

    bad = AccuracyEvaluator.evaluate_forecast([1.0, 2.0], [1.0])
    assert bad == {"rmse": 0.0, "mape": 0.0, "directional_accuracy": 0.0}

    all_nan = AccuracyEvaluator.evaluate_forecast([np.nan, np.nan], [1.0, 2.0])
    assert all_nan == {"rmse": 0.0, "mape": 0.0, "directional_accuracy": 0.0}

    all_zero = AccuracyEvaluator.evaluate_forecast([0.0, 0.0], [0.0, 0.0])
    assert all_zero["mape"] == 0.0
    assert AccuracyEvaluator.evaluate_directional_accuracy(np.array([1.0]), np.array([1.0])) == 0.0


def test_backtester_carries_forward_last_valid_price_on_nan_or_nonpositive():
    """NaN or <= 0 price bars carry forward last_valid_price instead of causing -100% drawdown."""
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "Adj Close": [100.0, np.nan, 0.0, -5.0, 105.0, 110.0],
            "Signal": [3, 2, 2, 2, 2, 0],
        },
        index=dates,
    )
    res, curve = StrategyBacktester(initial_capital=10000.0, fee=0.001).run_backtest(
        df, signal_column="Signal", interval="1d", ticker="AAPL", return_curve=True
    )
    assert res["max_drawdown_pct"] == 0.0
    assert (curve["Portfolio_Value"] > 9000.0).all()
    assert res["profit_factor"] == float("inf")


def test_backtester_losing_trades_and_risk_free_rate():
    """Verifies finite profit factor with mixed win/loss trades and missing Adj Close guard."""
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "Adj Close": [100.0, 90.0, 95.0, 110.0, 105.0, 100.0],
            "Signal": [3, 0, 3, 0, 2, 2],
        },
        index=dates,
    )
    res = StrategyBacktester(initial_capital=10000.0, fee=0.001).run_backtest(
        df, signal_column="Signal", interval="1d", ticker="AAPL", risk_free_rate=0.04
    )
    assert res["total_trades"] == 2
    assert res["win_rate_pct"] == 50.0
    assert np.isfinite(res["profit_factor"])
    assert res["profit_factor"] > 0

    with pytest.raises(ValueError, match="Adj Close"):
        StrategyBacktester().run_backtest(pd.DataFrame({"Signal": [2, 2]}))
    with pytest.raises(ValueError, match="empty"):
        StrategyBacktester().calculate_metrics(pd.DataFrame())
