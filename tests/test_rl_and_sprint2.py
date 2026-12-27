"""Unit & integration tests for Sprint 2+ features: DATA-201, ML-201 (RL), and ML-202 (Multi-Asset)."""

from unittest.mock import patch

import numpy as np
import pytest

import app
from src.config import (
    FEATURE_SCHEMA_V2,
    SUPPORTED_TIMEFRAMES,
    get_recommended_period,
)
from src.data.indicators import TechnicalIndicatorEngine
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.rl_agent import (
    DQNTradingAgent,
    TradingEnvironment,
    benchmark_rl_vs_classifier,
)
from src.models.signal_classifier import SignalClassifier


def test_data_201_weekly_and_monthly_recommended_periods(mock_ohlcv_dataframe, tmp_path, monkeypatch):
    """DATA-201: '1mo' is supported and '1wk'/'1mo' expand lookback for EMA200 warm-up."""
    assert "1mo" in SUPPORTED_TIMEFRAMES
    assert get_recommended_period("1wk") == "10y"
    assert get_recommended_period("1mo") == "max"
    assert get_recommended_period("1d") == "2y"
    assert get_recommended_period("1h") == "730d"

    proc = TechnicalIndicatorEngine.add_all_indicators(mock_ohlcv_dataframe, interval="1wk", ticker="AAPL")
    clf = SignalClassifier(model_path=tmp_path / "clf.pkl", feature_schema=FEATURE_SCHEMA_V2)
    clf.train(proc, ticker="AAPL", interval="1wk", save=False)
    fc = PriceTrajectoryForecaster(forecast_horizon=14, model_path=tmp_path / "fc.pth", feature_schema=FEATURE_SCHEMA_V2)
    fc._train_sklearn_fallback(proc, ticker="AAPL", interval="1wk", save=False)
    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    with patch("app.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe) as mock_fetch:
        app.analyze_chart_pipeline(None, "AAPL", "1wk", [])
    mock_fetch.assert_called_once_with(
        ticker="AAPL", period="10y", interval="1wk", allow_fallback=False
    )


def test_rl_trading_environment_mechanics_and_guards():
    """ML-201: TradingEnvironment enforces Gymnasium API, fees, and validation."""
    feats = np.linspace(-1.0, 1.0, 40, dtype=np.float32).reshape(10, 4)
    prices = np.array([100, 102, 104, 103, 105, 110, 108, 112, 115, 120], dtype=np.float64)

    env = TradingEnvironment(feats, prices, initial_capital=10000.0, transaction_fee=0.001)
    obs, info = env.reset(seed=7)
    assert obs.shape == (6,)
    assert info["position"] == 0
    assert info["equity"] == pytest.approx(10000.0)

    # Buy/Long (action=2) incurs 0.1% fee then earns 100->102 return
    obs1, rew1, term1, trunc1, info1 = env.step(2)
    expected_eq = 10000.0 * (1.0 - 0.001) * (102.0 / 100.0)
    assert obs1.shape == (6,)
    assert info1["position"] == 1
    assert info1["fee_paid"] == pytest.approx(10.0)
    assert info1["equity"] == pytest.approx(expected_eq)
    assert not term1 and not trunc1

    # Invalid action raises ValueError
    with pytest.raises(ValueError, match="Invalid action"):
        env.step(9)

    # Non-positive prices rejected
    with pytest.raises(ValueError, match="strictly positive"):
        TradingEnvironment(feats, np.zeros(10))

    # Run until terminal step
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(1)
        done = term or trunc
    assert done


def test_dqn_agent_train_save_tamper_and_benchmark(mock_ohlcv_dataframe, tmp_path):
    """ML-201: DQNTradingAgent trains, persists with .sha256, rejects tampering, and benchmarks vs classifier."""
    proc = TechnicalIndicatorEngine.add_all_indicators(mock_ohlcv_dataframe, interval="1d", ticker="BTC-USD")
    ckpt = tmp_path / "rl_dqn.pth"
    agent = DQNTradingAgent(model_path=ckpt, feature_schema=FEATURE_SCHEMA_V2, hidden_dim=16, seed=42)
    meta = agent.train(proc, episodes=3, batch_size=16, ticker="BTC-USD", interval="1d", save=True)

    assert meta["model_type"] == "DQNTradingAgent"
    assert ckpt.exists()
    assert ckpt.with_suffix(".pth.sha256").exists()

    reloaded = DQNTradingAgent(model_path=ckpt, feature_schema=FEATURE_SCHEMA_V2)
    assert reloaded.load_model() is True
    sigs = reloaded.predict_series(proc.tail(30))
    assert set(sigs.unique()).issubset({0, 2, 4})

    # Benchmark vs SignalClassifier
    clf = SignalClassifier(model_path=tmp_path / "clf.pkl", feature_schema=FEATURE_SCHEMA_V2)
    clf.train(proc, ticker="BTC-USD", interval="1d", save=False)
    bench = benchmark_rl_vs_classifier(proc, clf, reloaded, ticker="BTC-USD", interval="1d")
    assert "rl_agent" in bench and "signal_classifier" in bench
    assert "sharpe_ratio" in bench["rl_agent"]
    assert "sharpe_ratio" in bench["signal_classifier"]

    # Tampered sidecar must refuse loading
    sidecar = ckpt.with_suffix(".pth.sha256")
    sidecar.write_text("deadbeef" * 8, encoding="utf-8")
    tampered = DQNTradingAgent(model_path=ckpt, feature_schema=FEATURE_SCHEMA_V2)
    assert tampered.load_model() is False


def test_signal_classifier_multi_asset_and_app_banner(mock_ohlcv_dataframe, tmp_path):
    """ML-202: train_multi_asset pools per-asset purged splits and sets MULTI_ASSET metadata."""
    from scripts.train import _parse_tickers

    assert _parse_tickers("BTC-USD", "aapl, BTC-USD, msft, AAPL") == ["AAPL", "BTC-USD", "MSFT"]
    assert _parse_tickers("NVDA", "") == ["NVDA"]

    df_a = mock_ohlcv_dataframe.copy()
    df_b = mock_ohlcv_dataframe.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        df_b[col] = df_b[col] * 0.01  # drastically different price scale (FX-like)

    proc_a = TechnicalIndicatorEngine.add_all_indicators(df_a, interval="1d", ticker="AAPL")
    proc_b = TechnicalIndicatorEngine.add_all_indicators(df_b, interval="1d", ticker="EURUSD=X")

    clf = SignalClassifier(model_path=tmp_path / "multi_clf.pkl", feature_schema=FEATURE_SCHEMA_V2)
    res = clf.train_multi_asset(
        {"AAPL": proc_a, "EURUSD=X": proc_b},
        forward_periods=5,
        interval="1d",
        save=True,
    )
    assert res["metadata"]["trained_ticker"] == "MULTI_ASSET"
    assert res["metadata"]["trained_assets"] == ["AAPL", "EURUSD=X"]
    assert 0.0 <= res["accuracy"] <= 1.0
    assert res["metadata"]["n_train"] > len(proc_a)  # combined from both assets
