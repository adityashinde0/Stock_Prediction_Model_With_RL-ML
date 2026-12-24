"""Unit tests for UI helpers, Plotly terminal chart, and lazy Gradio UI build."""

from src.data.indicators import TechnicalIndicatorEngine
from src.ui.charts import (
    calculate_risk_metrics,
    create_plotly_forecast_chart,
    format_risk_card,
)


def _sample_trajectory():
    return {
        "last_observed_price": 100.0,
        "historical_dates": ["2025-01-01 00:00", "2025-01-02 00:00"],
        "historical_prices": [99.0, 100.0],
        "forecast_dates": [f"2025-01-{d:02d} 00:00" for d in range(3, 17)],
        "forecast_prices": [100.0 + i for i in range(1, 15)],
        "upper_bounds": [102.0 + i for i in range(1, 15)],
        "lower_bounds": [97.0 + i * 0.2 for i in range(1, 15)],
        "horizon_steps": 14,
    }


def test_risk_metrics_signal_aware_long_short_hold():
    """Risk Card computes LONG for BUY, SHORT for SELL, and neutral range for HOLD."""
    traj = _sample_trajectory()

    long_m = calculate_risk_metrics(traj, signal_label="STRONG BUY")
    assert long_m["direction"] == "LONG"
    assert long_m["stop_loss"] < long_m["current"] < long_m["take_profit"]
    assert long_m["rr_ratio"] > 0
    assert "Long Setup" in format_risk_card(long_m)

    short_traj = dict(traj)
    short_traj["forecast_prices"] = [100.0 - i for i in range(1, 15)]
    short_m = calculate_risk_metrics(short_traj, signal_label="SELL")
    assert short_m["direction"] == "SHORT"
    assert short_m["take_profit"] < short_m["current"] < short_m["stop_loss"]
    assert short_m["rr_ratio"] > 0
    assert "Short Setup" in format_risk_card(short_m)

    hold_m = calculate_risk_metrics(traj, signal_label="NEUTRAL / HOLD")
    assert hold_m["direction"] == "NEUTRAL"
    assert "Neutral Watch Range" in format_risk_card(hold_m)


def test_plotly_chart_has_three_subplots_and_aligned_rsi(mock_ohlcv_dataframe):
    """Chart renders Candlestick, Volume, and right-aligned RSI even on short processed windows."""
    # Only 210 raw rows -> processed_df has ~11 rows (much less than HISTORY_WINDOW=60)
    raw = mock_ohlcv_dataframe.iloc[:210].copy()
    proc = TechnicalIndicatorEngine.add_all_indicators(raw, interval="1d", ticker="AAPL")
    assert len(proc) < 60

    traj = {
        "last_observed_price": float(raw["Adj Close"].iloc[-1]),
        "historical_dates": [d.strftime("%Y-%m-%d %H:%M") for d in raw.index[-60:]],
        "historical_prices": raw["Adj Close"].tail(60).tolist(),
        "forecast_dates": [
            (raw.index[-1] + (raw.index[-1] - raw.index[-2]) * i).strftime("%Y-%m-%d %H:%M")
            for i in range(1, 15)
        ],
        "forecast_prices": [float(raw["Adj Close"].iloc[-1]) + i * 0.2 for i in range(1, 15)],
        "upper_bounds": [float(raw["Adj Close"].iloc[-1]) + i * 0.5 for i in range(1, 15)],
        "lower_bounds": [float(raw["Adj Close"].iloc[-1]) - i * 0.5 for i in range(1, 15)],
        "horizon_steps": 14,
    }

    fig = create_plotly_forecast_chart(
        ticker="AAPL",
        timeframe="1d",
        trajectory=traj,
        signal_label="BUY",
        processed_df=proc,
        raw_df=raw,
        overlay_choices=["EMA20", "EMA50"],
        risk_metrics=calculate_risk_metrics(traj, "BUY"),
    )

    rsi_traces = [t for t in fig.data if getattr(t, "name", "") == "RSI (14)"]
    assert len(rsi_traces) == 1
    # Final RSI x-value must align to the LAST raw candle date, not the oldest
    assert str(rsi_traces[0].x[-1]).startswith(raw.index[-1].strftime("%Y-%m-%d"))

    vol_traces = [t for t in fig.data if getattr(t, "name", "") == "Volume"]
    assert len(vol_traces) == 1


def test_app_builds_ui_without_eager_ocr_init():
    """Importing and building the Gradio UI must not trigger EasyOCR initialization."""
    import app

    assert app._ocr_engine is None
    demo = app.build_gradio_ui()
    assert demo is not None


def test_equity_curve_chart_handles_data_and_empty():
    import pandas as pd

    from src.ui.charts import create_equity_curve_chart

    empty_fig = create_equity_curve_chart(pd.DataFrame(), ticker="AAPL")
    assert len(empty_fig.data) == 0

    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    curve = pd.DataFrame(
        {
            "Portfolio_Value": [10000, 10200, 10100, 10400, 10600],
            "Benchmark_Value": [10000, 10050, 10100, 10200, 10250],
            "Drawdown_Pct": [0.0, 0.0, -0.98, 0.0, 0.0],
        },
        index=dates,
    )
    fig = create_equity_curve_chart(curve, ticker="AAPL")
    assert [t.name for t in fig.data] == ["Strategy Equity", "Buy & Hold", "Drawdown %"]


def test_app_defaults_to_v2_stationary_schema():
    """App global models must initialize with FEATURE_SCHEMA_VERSION (v2_stationary)."""
    import app
    from src.config import FEATURE_SCHEMA_VERSION

    assert app.classifier.feature_schema == FEATURE_SCHEMA_VERSION
    assert app.forecaster.feature_schema == FEATURE_SCHEMA_VERSION


def test_risk_metrics_and_chart_empty_guards_and_dynamic_conformal_legend():
    """Empty bounds/dates raise or return dark empty figure; legend uses dynamic uncertainty_scale."""
    import pytest

    bad_traj = _sample_trajectory()
    bad_traj["upper_bounds"] = []
    with pytest.raises(ValueError, match="non-empty"):
        calculate_risk_metrics(bad_traj, signal_label="BUY")

    empty_hist = _sample_trajectory()
    empty_hist["historical_dates"] = []
    fig_no_hist = create_plotly_forecast_chart("AAPL", "1d", empty_hist, "BUY")
    assert len(fig_no_hist.data) == 0

    empty_fc = _sample_trajectory()
    empty_fc["forecast_dates"] = []
    fig_no_fc = create_plotly_forecast_chart("AAPL", "1d", empty_fc, "BUY")
    assert len(fig_no_fc.data) == 0

    # Dynamic Forecast Cone (±X.XXσ) legend & sub-$10 4-decimal formatting
    fx_traj = {
        "last_observed_price": 1.0842,
        "historical_dates": ["2025-01-01 00:00", "2025-01-02 00:00"],
        "historical_prices": [1.0810, 1.0842],
        "forecast_dates": [f"2025-01-{d:02d} 00:00" for d in range(3, 17)],
        "forecast_prices": [1.0842 + i * 0.0012 for i in range(1, 15)],
        "upper_bounds": [1.0865 + i * 0.0015 for i in range(1, 15)],
        "lower_bounds": [1.0815 - i * 0.0005 for i in range(1, 15)],
        "horizon_steps": 14,
        "uncertainty_scale": 2.35,
    }
    fx_risk = calculate_risk_metrics(fx_traj, signal_label="BUY")
    assert fx_risk["stop_loss"] == 1.0808  # average of 1.0810 and 1.0805 -> 4 decimals
    card = format_risk_card(fx_risk)
    assert "$1.0842" in card
    assert "$1.0808" in card

    fx_fig = create_plotly_forecast_chart(
        ticker="EURUSD=X",
        timeframe="1d",
        trajectory=fx_traj,
        signal_label="BUY",
        risk_metrics=fx_risk,
    )
    trace_names = [getattr(t, "name", "") for t in fx_fig.data]
    assert "Forecast Cone (±2.35σ)" in trace_names
    fc_trace = next(t for t in fx_fig.data if getattr(t, "name", "") == "14-Period Forecast")
    assert ",.4f" in fc_trace.hovertemplate
    ann_texts = [a.text for a in fx_fig.layout.annotations]
    assert any("$1.0842" in t for t in ann_texts)


def test_analyze_pipeline_whitespace_overrides_cold_start_and_schemas(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """Tests whitespace override fallback, cold-start <25-row guard, mixed/legacy banners, and 4-dec UI."""
    from unittest.mock import patch

    import numpy as np

    import app
    from src.config import FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2
    from src.models.forecaster import PriceTrajectoryForecaster
    from src.models.signal_classifier import SignalClassifier

    # 1. Cold-start <25 processed rows guard when no saved model exists on disk
    fresh_clf = SignalClassifier(model_path=tmp_path / "none.pkl", feature_schema=FEATURE_SCHEMA_V2)
    fresh_fc = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=tmp_path / "none.pth", feature_schema=FEATURE_SCHEMA_V2
    )
    monkeypatch.setattr(app, "classifier", fresh_clf)
    monkeypatch.setattr(app, "forecaster", fresh_fc)

    short_raw = mock_ohlcv_dataframe.iloc[:210].copy()  # ~11 processed rows after EMA200
    with patch("app.MarketDataFetcher.fetch_data", return_value=short_raw):
        out_short = app.analyze_chart_pipeline(None, "AAPL", "1d", [])
    assert out_short[0] == "### ⚠️ INSUFFICIENT HISTORY"
    assert "at least **25** rows" in out_short[1]

    # 2. Sub-$10 FX data + whitespace overrides + mixed-schema banner
    fx_raw = mock_ohlcv_dataframe.copy()
    for c in ("Open", "High", "Low", "Close", "Adj Close"):
        fx_raw[c] = fx_raw[c] / 100.0
    fx_proc = TechnicalIndicatorEngine.add_all_indicators(fx_raw, interval="1d", ticker="EURUSD=X")

    clf_v1 = SignalClassifier(model_path=tmp_path / "c1.pkl", feature_schema=FEATURE_SCHEMA_V1)
    clf_v1.train(fx_proc, ticker="EURUSD=X", interval="1d", save=False)
    fc_v2 = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=tmp_path / "f2.pth", feature_schema=FEATURE_SCHEMA_V2
    )
    fc_v2._train_sklearn_fallback(fx_proc, ticker="EURUSD=X", interval="1d", save=False)

    monkeypatch.setattr(app, "classifier", clf_v1)
    monkeypatch.setattr(app, "forecaster", fc_v2)

    live_fx = float(fx_raw["Adj Close"].iloc[-1])
    mock_ocr = {
        "ticker": "EURUSD=X",
        "timeframe": "1d",
        "observed_price": live_fx * 1.05,
        "confidence_score": 0.90,
        "fallback_used": False,
        "raw_text": ["EURUSD", "1D"],
    }
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    with patch("app._run_gpu_ocr", return_value=mock_ocr), patch(
        "app.MarketDataFetcher.fetch_data", return_value=fx_raw
    ) as mock_fetch:
        res = app.analyze_chart_pipeline(dummy_img, "   ", "  ", [])

    # Whitespace overrides must fall back to OCR-detected EURUSD=X / 1d
    mock_fetch.assert_called_once_with(
        ticker="EURUSD=X", period="2y", interval="1d", allow_fallback=False
    )
    assert "Classifier `v1_raw` | Forecaster `v2_stationary`" in res[1]
    assert f"${live_fx:,.4f}" in res[1]
    assert "Mixed Feature Schemas" in res[6]
    assert f"${live_fx:,.4f}" in res[6]

    # 3. Legacy v1_raw banner when both models are v1_raw
    fc_v1 = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=tmp_path / "f1.pth", feature_schema=FEATURE_SCHEMA_V1
    )
    fc_v1._train_sklearn_fallback(fx_proc, ticker="EURUSD=X", interval="1d", save=False)
    monkeypatch.setattr(app, "forecaster", fc_v1)

    with patch("app._run_gpu_ocr", return_value=mock_ocr), patch(
        "app.MarketDataFetcher.fetch_data", return_value=fx_raw
    ):
        res_legacy = app.analyze_chart_pipeline(dummy_img, "AUTO-DETECT", "AUTO-DETECT", [])
    assert "Legacy Feature Schema Active" in res_legacy[6]


def test_theme_backdrop_and_awaiting_figure():
    """Theme must compare cleanly against Gradio built-ins, and visual helpers must render."""
    from gradio import utils

    from src.ui.theme import (
        build_footer_html,
        build_gradio_theme,
        build_topbar_and_hero_html,
        build_wave_backdrop_html,
        create_awaiting_forecast_figure,
    )

    theme = build_gradio_theme()
    theme_dict = theme.to_dict()
    assert not any(theme_dict == b.to_dict() for b in utils.BUILT_IN_THEMES.values())

    backdrop_html = build_wave_backdrop_html()
    assert "sv-ribbon-svg" in backdrop_html
    assert "sv-ribbon-pulse-l" in backdrop_html

    header_html = build_topbar_and_hero_html()
    assert "Stock Vision Predictor" in header_html
    assert "LIVE TERMINAL" in header_html
    assert "aDi" in build_footer_html()

    awaiting_fig = create_awaiting_forecast_figure()
    assert awaiting_fig.layout.paper_bgcolor == "#fbfdfb"
    assert len(awaiting_fig.data) == 3
