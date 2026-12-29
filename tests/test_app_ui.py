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
    assert "INSUFFICIENT HISTORY" in out_short[0]
    assert "<svg" in out_short[0]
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


def test_html_escaping_in_banner_and_plotly_titles(mock_ohlcv_dataframe, tmp_path, monkeypatch):
    """Malicious ticker/HTML payloads must be HTML-escaped in sanity_banner and Plotly titles."""
    from unittest.mock import patch

    import numpy as np

    import app
    from src.config import FEATURE_SCHEMA_V2
    from src.models.forecaster import PriceTrajectoryForecaster
    from src.models.signal_classifier import SignalClassifier
    from src.ui.charts import _empty_chart_figure, create_equity_curve_chart

    xss_ticker = "<script>alert(1)</script>"
    empty_fig = _empty_chart_figure(f"No data for {xss_ticker}", height=520)
    assert "<script>" not in empty_fig.layout.title.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in empty_fig.layout.title.text
    assert empty_fig.layout.height == 520

    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker=xss_ticker
    )
    clf = SignalClassifier(model_path=tmp_path / "c.pkl", feature_schema=FEATURE_SCHEMA_V2)
    clf.train(proc, ticker="OTHER-TICKER", interval="1d", save=False)
    fc = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=tmp_path / "f.pth", feature_schema=FEATURE_SCHEMA_V2
    )
    fc._train_sklearn_fallback(proc, ticker="OTHER-TICKER", interval="1d", save=False)

    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    mock_ocr = {
        "ticker": xss_ticker,
        "timeframe": "1d",
        "observed_price": None,
        "confidence_score": 0.9,
        "fallback_used": True,
        "raw_text": [],
    }
    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    with patch("app._run_gpu_ocr", return_value=mock_ocr), patch(
        "app.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe
    ):
        res = app.analyze_chart_pipeline(dummy_img, xss_ticker, "1d", [])

    forecast_fig = res[2]
    equity_fig = res[4]
    sanity_banner = res[6]

    assert "<script>" not in forecast_fig.layout.title.text.lower()
    assert "&lt;SCRIPT&gt;ALERT(1)&lt;/SCRIPT&gt;" in forecast_fig.layout.title.text
    assert "<script>" not in equity_fig.layout.title.text.lower()
    assert "&lt;SCRIPT&gt;ALERT(1)&lt;/SCRIPT&gt;" in equity_fig.layout.title.text
    assert "<script>" not in sanity_banner.lower()
    assert "&lt;SCRIPT&gt;ALERT(1)&lt;/SCRIPT&gt;" in sanity_banner

    # Direct equity chart call with malicious ticker
    eq = create_equity_curve_chart(
        mock_ohlcv_dataframe.iloc[:5].assign(
            Portfolio_Value=10000.0, Benchmark_Value=10000.0, Drawdown_Pct=0.0
        ),
        ticker=xss_ticker,
    )
    assert "<script>" not in eq.layout.title.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in eq.layout.title.text


def test_cold_start_request_local_isolation(mock_ohlcv_dataframe, tmp_path, monkeypatch):
    """Cold-start training must run on request-local instances without mutating app globals."""
    from unittest.mock import patch

    import app
    from src.config import FEATURE_SCHEMA_V2
    from src.models.forecaster import PriceTrajectoryForecaster
    from src.models.signal_classifier import SignalClassifier

    fresh_clf = SignalClassifier(
        model_path=tmp_path / "missing_clf.pkl", feature_schema=FEATURE_SCHEMA_V2
    )
    fresh_fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "missing_fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
    )
    monkeypatch.setattr(app, "classifier", fresh_clf)
    monkeypatch.setattr(app, "forecaster", fresh_fc)

    with patch("app.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe):
        res = app.analyze_chart_pipeline(None, "AAPL", "1d", [])

    assert res[0].startswith("### ")
    assert "PREDICTED SIGNAL:" in res[0]
    assert "<svg" in res[0]
    assert fresh_clf.model is None
    assert fresh_fc.model is None


def test_fail_closed_when_disk_checkpoint_load_fails(mock_ohlcv_dataframe, tmp_path, monkeypatch):
    """Corrupted/unverified existing checkpoints must fail closed rather than cold-start training."""
    from unittest.mock import patch

    import app
    from src.config import FEATURE_SCHEMA_V2
    from src.models.forecaster import PriceTrajectoryForecaster
    from src.models.signal_classifier import SignalClassifier

    bad_clf_path = tmp_path / "bad_clf.pkl"
    bad_clf_path.write_bytes(b"corrupted")
    bad_clf = SignalClassifier(model_path=bad_clf_path, feature_schema=FEATURE_SCHEMA_V2)

    valid_fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
    )
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    valid_fc._train_sklearn_fallback(proc, ticker="AAPL", interval="1d", save=False)

    monkeypatch.setattr(app, "classifier", bad_clf)
    monkeypatch.setattr(app, "forecaster", valid_fc)

    with patch.object(bad_clf, "load_model", return_value=False) as mock_load, patch(
        "app.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe
    ):
        res = app.analyze_chart_pipeline(None, "AAPL", "1d", [])

    mock_load.assert_called_once()
    assert "CHECKPOINT INTEGRITY ERROR" in res[0]
    assert "<svg" in res[0]
    assert res[2].layout.height == 520
    assert res[4].layout.height == 320
    assert "Checkpoint Integrity Error" in res[6]
    assert bad_clf.model is None

    # Also test forecaster checkpoint integrity failure
    valid_clf = SignalClassifier(model_path=tmp_path / "ok.pkl", feature_schema=FEATURE_SCHEMA_V2)
    valid_clf.train(proc, ticker="AAPL", interval="1d", save=False)
    bad_fc_path = tmp_path / "bad_fc.pth"
    bad_fc_path.write_bytes(b"corrupted")
    bad_fc = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=bad_fc_path, feature_schema=FEATURE_SCHEMA_V2
    )
    monkeypatch.setattr(app, "classifier", valid_clf)
    monkeypatch.setattr(app, "forecaster", bad_fc)

    with patch.object(bad_fc, "load_model", return_value=False) as mock_fc_load, patch(
        "app.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe
    ):
        res_fc = app.analyze_chart_pipeline(None, "AAPL", "1d", [])

    mock_fc_load.assert_called_once()
    assert "CHECKPOINT INTEGRITY ERROR" in res_fc[0]
    assert "<svg" in res_fc[0]
    assert res_fc[2].layout.height == 520
    assert res_fc[4].layout.height == 320
    assert "Checkpoint Integrity Error" in res_fc[6]


def test_live_price_zero_guard_and_empty_market_data_banner(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """Guards live_price <= 0 against ZeroDivisionError and returns non-empty sanity_banner on empty data."""
    from unittest.mock import patch

    import numpy as np
    import pandas as pd

    import app
    from src.config import FEATURE_SCHEMA_V2
    from src.models.forecaster import PriceTrajectoryForecaster
    from src.models.signal_classifier import SignalClassifier

    # 1. Empty raw_df returns non-empty sanity_banner, themed 520/320 figures, and escaped ticker
    with patch("app.MarketDataFetcher.fetch_data", return_value=pd.DataFrame()):
        res_empty = app.analyze_chart_pipeline(None, "<img src=x onerror=alert(1)>", "1d", [])
    assert "ERROR: No Market Data" in res_empty[0]
    assert "<svg" in res_empty[0]
    assert res_empty[2].layout.height == 520
    assert res_empty[4].layout.height == 320
    assert "<img" not in res_empty[6].lower()
    assert "&lt;IMG SRC=X ONERROR=ALERT(1)&gt;" in res_empty[6]
    assert "No Market Data" in res_empty[6]

    # 2. live_price <= 0 guard during OCR comparison
    zero_raw = mock_ohlcv_dataframe.copy()
    zero_raw.iloc[-1, zero_raw.columns.get_loc("Adj Close")] = 0.0
    zero_raw.iloc[-1, zero_raw.columns.get_loc("Close")] = 0.0

    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    clf = SignalClassifier(model_path=tmp_path / "c.pkl", feature_schema=FEATURE_SCHEMA_V2)
    clf.train(proc, ticker="AAPL", interval="1d", save=False)
    fc = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=tmp_path / "f.pth", feature_schema=FEATURE_SCHEMA_V2
    )
    fc._train_sklearn_fallback(proc, ticker="AAPL", interval="1d", save=False)
    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    mock_ocr = {
        "ticker": "AAPL",
        "timeframe": "1d",
        "observed_price": 150.0,
        "confidence_score": 0.95,
        "fallback_used": False,
        "raw_text": ["AAPL", "1D", "150.00"],
    }
    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    with patch("app._run_gpu_ocr", return_value=mock_ocr), patch(
        "app.MarketDataFetcher.fetch_data", return_value=zero_raw
    ):
        res_zero = app.analyze_chart_pipeline(dummy_img, "AUTO-DETECT", "AUTO-DETECT", [])

    assert "Invalid Live Price" in res_zero[6]


def test_svg_icons_scale_to_one_to_one_viewport():
    """Icons must scale 24x24 paths into matching width/height so sanitizers cannot crop them."""
    from src.ui.icons import consensus_badge_html, svg_icon

    for name, size in [
        ("check-circle", 13),
        ("target", 14),
        ("arrow-down-circle", 14),
        ("arrow-up-circle", 14),
        ("dot", 12),
        ("shield", 18),
        ("activity", 19),
    ]:
        markup = svg_icon(name, tone="ok", size=size)
        assert f'width="{size}" height="{size}"' in markup
        assert f'viewBox="0 0 {size} {size}"' in markup
        assert f'transform="scale({size / 24.0:.4f})"' in markup
        assert "\n" not in markup

    badge = consensus_badge_html("ALIGNED", "ALIGNED")
    assert 'transform="scale(' in badge
    assert "ALIGNED" in badge
