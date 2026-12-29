"""
Offline UI, Multi-Currency, News/Shock Context & Prediction Memory Tests (M4).
Uses tmp_path SQLite databases and mocked market/news/OCR dependencies so tests
remain fast, deterministic, and completely isolated from data/stockpred.db.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

import app
from src.config import FEATURE_SCHEMA_V2
from src.data.indicators import TechnicalIndicatorEngine
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.signal_classifier import SignalClassifier
from src.storage.memory_store import MemoryStore
from src.ui.charts import (
    _format_price,
    calculate_risk_metrics,
    create_equity_curve_chart,
    create_plotly_forecast_chart,
    format_risk_card,
)


def _train_temp_models(df: pd.DataFrame, tmp_path, ticker: str = "AAPL"):
    proc = TechnicalIndicatorEngine.add_all_indicators(df, interval="1d", ticker=ticker)
    clf = SignalClassifier(model_path=tmp_path / "clf.pkl", feature_schema=FEATURE_SCHEMA_V2)
    clf.train(proc, ticker=ticker, interval="1d", save=False)
    fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
    )
    fc._train_sklearn_fallback(proc, ticker=ticker, interval="1d", save=False)
    return clf, fc


def test_multi_currency_formatting_and_charts():
    """Verifies currency symbols across USD, INR, JPY, EUR, GBP, GBp, HKD and Plotly outputs."""
    assert _format_price(100.0) == "$100.00"
    assert _format_price(1.0842, "USD") == "$1.0842"
    assert _format_price(2850.5, "INR") == "₹2,850.50"
    assert _format_price(3120.0, "JPY") == "¥3,120.00"
    assert _format_price(185.25, "EUR") == "€185.25"
    assert _format_price(124.5, "GBP") == "£124.50"
    assert _format_price(11240.0, "GBp") == "11,240.00p"
    assert _format_price(380.4, "HKD") == "HK$380.40"
    assert _format_price(-5.25, "EUR") == "-€5.2500"

    traj = {
        "last_observed_price": 2500.0,
        "historical_dates": ["2025-01-01 00:00", "2025-01-02 00:00"],
        "historical_prices": [2480.0, 2500.0],
        "forecast_dates": [f"2025-01-{d:02d} 00:00" for d in range(3, 17)],
        "forecast_prices": [2500.0 + i * 10 for i in range(1, 15)],
        "upper_bounds": [2530.0 + i * 12 for i in range(1, 15)],
        "lower_bounds": [2470.0 + i * 5 for i in range(1, 15)],
        "horizon_steps": 14,
        "uncertainty_scale": 1.75,
    }
    risk = calculate_risk_metrics(traj, signal_label="BUY")
    risk_md = format_risk_card(risk, currency="INR")
    assert "₹2,500.00" in risk_md
    assert "₹2,640.00" in risk_md

    fig = create_plotly_forecast_chart(
        ticker="RELIANCE.NS",
        timeframe="1d",
        trajectory=traj,
        signal_label="BUY",
        risk_metrics=risk,
        currency="INR",
    )
    assert "Price (INR)" in fig.layout.yaxis.title.text
    fc_trace = next(t for t in fig.data if getattr(t, "name", "") == "14-Period Forecast")
    assert "₹%{y:,.2f}" in fc_trace.hovertemplate
    ann_texts = [a.text for a in fig.layout.annotations]
    assert any("₹2,500.00" in t for t in ann_texts)

    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    eq_df = pd.DataFrame(
        {
            "Portfolio_Value": [10000, 10150, 10200, 10350],
            "Benchmark_Value": [10000, 10020, 10080, 10120],
            "Drawdown_Pct": [0.0, 0.0, 0.0, 0.0],
        },
        index=dates,
    )
    eq_fig = create_equity_curve_chart(eq_df, ticker="RELIANCE.NS", currency="INR")
    assert "Equity (₹)" in eq_fig.layout.yaxis.title.text
    assert "Strategy: ₹%{y:,.2f}" in eq_fig.data[0].hovertemplate


def test_ui_pipeline_full_history_news_adjustment_and_memory_persistence(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """
    Verifies:
      - 4-arg analyze_chart_pipeline preserves 7-tuple & does not write DB.
      - _ui_analyze_chart_pipeline fetches full history, scores news, applies bounded
        adjustment, saves ticker prediction in INR with UTC ISO8601 dates, and renders
        News & Historical Shock Context HTML safely.
    """
    db_path = tmp_path / "test_stockpred.db"
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    intl_df = mock_ohlcv_dataframe.copy()
    for c in ("Open", "High", "Low", "Close", "Adj Close"):
        intl_df[c] = intl_df[c] * 25.0
    # Inject a deterministic shock bar for summarize_historical_shocks
    intl_df.iloc[250, intl_df.columns.get_loc("Volume")] = 90_000_000
    intl_df.iloc[250, intl_df.columns.get_loc("Close")] *= 1.12
    intl_df.iloc[250, intl_df.columns.get_loc("Adj Close")] *= 1.12
    intl_df.attrs["currency"] = "INR"

    clf, fc = _train_temp_models(intl_df, tmp_path, ticker="RELIANCE.NS")
    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mock_news = {
        "ticker": "RELIANCE.NS",
        "articles": [
            {
                "article_id": "art-1",
                "ticker": "RELIANCE.NS",
                "title": "Reliance beats estimates on strong retail growth",
                "source": "Reuters",
                "url": "https://example.com/news/1",
                "published_at": now_iso,
                "sentiment_score": 0.72,
                "sentiment_label": "BULLISH",
                "event_tags": ["EARNINGS"],
            }
        ],
        "news_df": pd.DataFrame(
            {
                "published_at": pd.to_datetime([now_iso], utc=True),
                "sentiment_score": [0.72],
            }
        ),
        "sentiment_score": 0.72,
        "sentiment_label": "BULLISH",
        "coverage_count": 1,
        "sources_used": ["google_news_rss"],
        "errors": [],
    }

    # 1. Direct 4-arg analyze_chart_pipeline stays isolated from DB and uses fetch_data
    with patch("app.MarketDataFetcher.fetch_data", return_value=intl_df) as mock_fd, patch(
        "app.NewsEngine.fetch_and_score", return_value=mock_news
    ):
        res_7 = app.analyze_chart_pipeline(None, "RELIANCE.NS", "1d", [])
    assert len(res_7) == 7
    mock_fd.assert_called_once()
    assert not db_path.exists()

    # 2. UI wrapper calls fetch_full_history, saves to MemoryStore, returns 8 outputs
    with patch("app.MarketDataFetcher.fetch_full_history", return_value=intl_df) as mock_ffh, patch(
        "app.NewsEngine.fetch_and_score", return_value=mock_news
    ):
        res_8 = app._ui_analyze_chart_pipeline(
            None,
            "RELIANCE.NS",
            "1d",
            ["EMA20"],
            full_history=True,
            save_memory=True,
            news_enabled=True,
        )

    assert len(res_8) == 8
    mock_ffh.assert_called_once_with(ticker="RELIANCE.NS", interval="1d", use_disk_cache=True)
    assert "₹" in res_8[1]  # metadata_summary
    assert "₹" in res_8[5]  # risk_card_md
    assert "Bounded news adjustment applied" in res_8[7]
    assert "Reliance beats estimates" in res_8[7]
    assert "PRE-ARCHIVE HISTORICAL SHOCK DRIVERS" in res_8[7]

    assert db_path.exists()
    with MemoryStore(db_path) as store:
        preds = store.list_predictions(limit=10)
    assert len(preds) == 1
    p = preds[0]
    assert p["source"] == "ticker"
    assert p["ticker"] == "RELIANCE.NS"
    assert p["currency"] == "INR"
    assert p["contaminated"] == 0
    assert p["status"] == "PENDING"
    assert p["anchor_date"].endswith("T10:00:00Z")
    assert p["signal_target_date"].endswith("Z")
    assert p["target_date"].endswith("Z")
    assert p["news_context"]["news_adjustment_applied"]["applied"] is True
    assert len(p["anomaly_context"]["historical_shocks"]) >= 1


def test_chart_image_persistence_and_contamination_rules(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """Verifies source='chart_image' and contaminated flag rules for OCR fallback & stale prices."""
    db_path = tmp_path / "img_contam.db"
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    df = mock_ohlcv_dataframe.copy()
    df.attrs["currency"] = "USD"
    live_px = float(df["Adj Close"].iloc[-1])
    clf, fc = _train_temp_models(df, tmp_path, ticker="AAPL")
    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    empty_news = {
        "ticker": "AAPL",
        "articles": [],
        "news_df": pd.DataFrame(columns=["published_at", "sentiment_score"]),
        "sentiment_score": 0.0,
        "sentiment_label": "NEUTRAL",
        "coverage_count": 0,
        "sources_used": [],
        "errors": [],
    }
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)

    cases = [
        # (ocr_res, override_ticker, expected_contaminated)
        (
            {
                "ticker": "AAPL",
                "timeframe": "1d",
                "observed_price": live_px * 1.01,
                "confidence_score": 0.92,
                "fallback_used": False,
                "raw_text": ["AAPL", "1D"],
            },
            "AUTO-DETECT",
            0,
        ),
        (
            {
                "ticker": "AAPL",
                "timeframe": "1d",
                "observed_price": live_px * 1.12,  # >5% stale screenshot
                "confidence_score": 0.92,
                "fallback_used": False,
                "raw_text": ["AAPL", "1D"],
            },
            "AUTO-DETECT",
            1,
        ),
        (
            {
                "ticker": "BTC-USD",
                "timeframe": "1d",
                "observed_price": None,
                "confidence_score": 0.0,
                "fallback_used": True,  # OCR failed without explicit override
                "raw_text": [],
            },
            "AUTO-DETECT",
            1,
        ),
        (
            {
                "ticker": "BTC-USD",
                "timeframe": "1d",
                "observed_price": None,
                "confidence_score": 0.0,
                "fallback_used": True,  # OCR failed BUT user provided explicit override
                "raw_text": [],
            },
            "AAPL",
            0,
        ),
    ]

    with patch("app.MarketDataFetcher.fetch_full_history", return_value=df), patch(
        "app.NewsEngine.fetch_and_score", return_value=empty_news
    ):
        for ocr_payload, ov_ticker, _ in cases:
            with patch("app._run_gpu_ocr", return_value=ocr_payload):
                app._ui_analyze_chart_pipeline(
                    dummy_img,
                    ov_ticker,
                    "1d",
                    [],
                    full_history=True,
                    save_memory=True,
                    news_enabled=True,
                )

    with MemoryStore(db_path) as store:
        # list_predictions returns newest first; order by id ascending to match cases
        preds = sorted(store.list_predictions(limit=10), key=lambda x: x["id"])

    assert len(preds) == 4
    for pred, (_, _, expected_contam) in zip(preds, cases):
        assert pred["source"] == "chart_image"
        assert pred["contaminated"] == expected_contam
        assert pred["ocr_metadata"] is not None


def test_xss_escaping_in_news_shock_and_memory_panels():
    """Malicious HTML/JS payloads in news headlines, URLs, sources, and DB fields must be escaped."""
    malicious_news = {
        "sentiment_score": -0.65,
        "sentiment_label": "BEARISH",
        "coverage_count": 1,
        "sources_used": ["<script>xss()</script>"],
        "articles": [
            {
                "title": '<img src=x onerror="alert(1)">Crash warning',
                "source": "<script>evil()</script>",
                "url": "javascript:alert(1)",
                "published_at": "2026-01-01T12:00:00Z",
                "sentiment_score": -0.8,
                "sentiment_label": "BEARISH",
                "event_tags": ["<svg onload=alert(2)>"],
            }
        ],
    }
    malicious_shocks = [
        {
            "date": "2025-12-01",
            "driver_tag": "<script>shock()</script>",
            "return_pct": -9.5,
            "gap_pct": -4.2,
            "volume_zscore": 4.1,
            "shock_score": -4.5,
        }
    ]
    ns_html = app._render_news_shock_html(
        ticker="<script>bad</script>",
        news_enabled=True,
        news_ctx=malicious_news,
        news_adj={"applied": True, "prob_shift_pct": -4.0, "drift_shift_pct": -0.5},
        historical_shocks=malicious_shocks,
        latest_shock={"Event_Shock_Score": -2.0},
    )
    assert "<script>" not in ns_html.lower()
    assert "<img" not in ns_html.lower()
    assert "<svg onload" not in ns_html.lower()
    assert "javascript:" not in ns_html.lower()
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;Crash warning" in ns_html
    assert "&lt;script&gt;shock()&lt;/script&gt;" in ns_html

    bad_pred = [
        {
            "id": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "ticker": "<script>T</script>",
            "source": "ticker",
            "interval": "1d",
            "currency": "USD",
            "signal_label": "<img src=x onerror=alert(3)>",
            "observed_price": 100.0,
            "predicted_price": 105.0,
            "predicted_return_pct": 5.0,
            "target_date": "2026-01-20T21:00:00Z",
            "status": "PENDING",
            "contaminated": 0,
            "outcomes": {},
        }
    ]
    tbl_html = app._render_memory_table_html(bad_pred)
    assert "<script>" not in tbl_html.lower()
    assert "<img" not in tbl_html.lower()
    assert "&lt;script&gt;T&lt;/script&gt;" in tbl_html


def test_memory_tab_ui_and_callbacks_settle_and_update(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """Tests Memory tab components, lazy OCR preservation, settlement callback, and gated update callback."""
    db_path = tmp_path / "memory_tab.db"
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    # Build UI and verify controls & lazy OCR invariant
    assert app._ocr_engine is None
    demo = app.build_gradio_ui()
    assert app._ocr_engine is None
    cfg = demo.get_config_file()
    labels = [
        c.get("props", {}).get("label")
        for c in cfg["components"]
        if isinstance(c.get("props"), dict)
    ]
    assert "Full Listing History (Since IPO)" in labels
    assert "Save to Prediction Memory" in labels
    assert "Include Free Financial News" in labels

    # Seed a due prediction from 30 days ago
    anchor_dt = datetime.now(timezone.utc) - timedelta(days=30)
    sig_target_dt = anchor_dt + timedelta(days=7)
    traj_target_dt = anchor_dt + timedelta(days=20)
    with MemoryStore(db_path) as store:
        store.save_prediction(
            source="ticker",
            ticker="AAPL",
            currency="USD",
            interval="1d",
            anchor_date=anchor_dt.strftime("%Y-%m-%dT21:00:00Z"),
            signal_target_date=sig_target_dt.strftime("%Y-%m-%dT21:00:00Z"),
            target_date=traj_target_dt.strftime("%Y-%m-%dT21:00:00Z"),
            observed_price=100.0,
            predicted_price=108.0,
            predicted_direction="BULLISH",
            signal_class=3,
            signal_label="BUY",
            confidence_score=65.0,
            model_version="dl:hist_gb",
            feature_schema="v4_context",
            predicted_trajectory=[100.5 + i * 0.5 for i in range(14)],
            news_context={},
            anomaly_context={},
            contaminated=0,
        )

    # Create a fresh market frame covering anchor_dt .. today
    dates = pd.date_range(
        start=(anchor_dt - timedelta(days=5)).date(),
        periods=35,
        freq="D",
    )
    settle_df = pd.DataFrame(
        {
            "Open": np.linspace(99.0, 110.0, len(dates)),
            "High": np.linspace(100.5, 111.5, len(dates)),
            "Low": np.linspace(98.5, 109.5, len(dates)),
            "Close": np.linspace(100.0, 111.0, len(dates)),
            "Adj Close": np.linspace(100.0, 111.0, len(dates)),
            "Volume": np.full(len(dates), 1_000_000),
        },
        index=dates,
    )

    with patch("app.MarketDataFetcher.fetch_full_history", return_value=settle_df):
        banner_settle, sum_html, tbl_html = app._ui_settle_due_predictions(db_path=db_path)

    assert "Settlement Complete" in banner_settle
    assert "1 Settled" in sum_html
    assert "SETTLED" in tbl_html

    # Gated update with < 5 settled outcomes skips cleanly
    banner_skip, sum_skip, _ = app._ui_run_self_learning_update(
        db_path=db_path, models_dir=tmp_path / "models_empty"
    )
    assert "Update Skipped" in banner_skip

    # Promoted update callback reloads app models cleanly
    fake_promoted = {
        "status": "promoted",
        "promoted": True,
        "settled_count": 6,
        "baseline_sharpe": 0.4,
        "candidate_sharpe": 0.9,
        "baseline_rmse": 0.04,
        "candidate_rmse": 0.03,
    }
    with patch(
        "app.SelfLearningPipeline.run_gated_update", return_value=fake_promoted
    ), patch.object(app.classifier, "load_model", return_value=True) as mock_clf_reload, patch.object(
        app.forecaster, "load_model", return_value=True
    ) as mock_fc_reload:
        banner_prom, _, _ = app._ui_run_self_learning_update(
            db_path=db_path, models_dir=tmp_path / "models_prom"
        )
    assert "Self-Learning Update Promoted" in banner_prom
    mock_clf_reload.assert_called_once()
    mock_fc_reload.assert_called_once()

    # Rejected regression callback preserves baseline
    fake_rejected = {
        "status": "rejected_regression",
        "promoted": False,
        "settled_count": 6,
        "baseline_sharpe": 0.9,
        "candidate_sharpe": 0.2,
        "baseline_rmse": 0.03,
        "candidate_rmse": 0.06,
    }
    with patch("app.SelfLearningPipeline.run_gated_update", return_value=fake_rejected):
        banner_rej, _, _ = app._ui_run_self_learning_update(
            db_path=db_path, models_dir=tmp_path / "models_rej"
        )
    assert "Candidate Rejected (Baseline Preserved)" in banner_rej

    # Refresh callback
    banner_ref, sum_ref, tbl_ref = app._ui_refresh_memory(db_path=db_path)
    assert "Memory Refreshed" in banner_ref
    assert "AAPL" in tbl_ref
    assert "1 Settled" in sum_ref


def test_ui_short_ipo_adaptive_warmup_and_news_disabled(
    short_ohlcv_dataframe, tmp_path, monkeypatch
):
    """Verifies full_history=True handles short-IPO (<200 bars) via adaptive_warmup and news_enabled=False."""
    db_path = tmp_path / "short_ipo.db"
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    short_df = short_ohlcv_dataframe.copy()
    short_df.attrs["currency"] = "EUR"

    fresh_clf = SignalClassifier(
        model_path=tmp_path / "none_clf.pkl", feature_schema=FEATURE_SCHEMA_V2
    )
    fresh_fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "none_fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
    )
    monkeypatch.setattr(app, "classifier", fresh_clf)
    monkeypatch.setattr(app, "forecaster", fresh_fc)

    with patch("app.MarketDataFetcher.fetch_full_history", return_value=short_df), patch(
        "app.NewsEngine.fetch_and_score"
    ) as mock_news_call:
        out = app._ui_analyze_chart_pipeline(
            None,
            "SAP.DE",
            "1d",
            [],
            full_history=True,
            save_memory=True,
            news_enabled=False,
        )

    mock_news_call.assert_not_called()
    assert "PREDICTED SIGNAL:" in out[0]
    assert "€" in out[1]
    assert "NEWS DISABLED" in out[7]
    with MemoryStore(db_path) as store:
        preds = store.list_predictions(limit=5)
    assert len(preds) == 1
    assert preds[0]["ticker"] == "SAP.DE"
    assert preds[0]["currency"] == "EUR"


def test_tampered_dl_forecaster_pkl_sidecar_fails_closed(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """
    Regression test for Gate 2B Blocker B1:
    When models/dl_forecaster.pkl + tampered .sha256 exist (with no .pth or
    price_forecaster.pkl), analyze_chart_pipeline must fail closed with
    'Checkpoint Integrity Error' even when processed rows < 25, without cold-start fallback.
    """
    proc = TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )
    valid_clf = SignalClassifier(
        model_path=tmp_path / "signal_classifier.pkl", feature_schema=FEATURE_SCHEMA_V2
    )
    valid_clf.train(proc, ticker="AAPL", interval="1d", save=True)

    # Create only dl_forecaster.pkl + tampered .sha256 (no dl_forecaster.pth, no price_forecaster.pkl)
    fc_pkl = tmp_path / "dl_forecaster.pkl"
    fc_pkl.write_bytes(b"tampered-forecaster-payload")
    (tmp_path / "dl_forecaster.pkl.sha256").write_text("0" * 64, encoding="utf-8")

    # Reset in-memory globals to mirror fresh app startup pointing at tmp_path checkpoints
    startup_clf = SignalClassifier(
        model_path=tmp_path / "signal_classifier.pkl", feature_schema=FEATURE_SCHEMA_V2
    )
    startup_fc = PriceTrajectoryForecaster(
        forecast_horizon=14, feature_schema=FEATURE_SCHEMA_V2
    )
    startup_fc.model_path = tmp_path / "dl_forecaster.pth"
    startup_fc.sklearn_path = tmp_path / "price_forecaster.pkl"

    monkeypatch.setattr(app, "classifier", startup_clf)
    monkeypatch.setattr(app, "forecaster", startup_fc)

    # Verify both full dataframe and <25 processed rows (210 raw rows) fail closed
    for df_case in (mock_ohlcv_dataframe, mock_ohlcv_dataframe.iloc[:210].copy()):
        with patch("app.MarketDataFetcher.fetch_data", return_value=df_case), patch(
            "app.NewsEngine.fetch_and_score",
            return_value={
                "ticker": "AAPL",
                "articles": [],
                "news_df": pd.DataFrame(columns=["published_at", "sentiment_score"]),
                "sentiment_score": 0.0,
                "sentiment_label": "NEUTRAL",
                "coverage_count": 0,
                "sources_used": [],
                "errors": [],
            },
        ):
            res = app.analyze_chart_pipeline(None, "AAPL", "1d", [])

        assert "CHECKPOINT INTEGRITY ERROR" in res[0]
        assert "Checkpoint Integrity Error" in res[6]
        assert "dl_forecaster.pkl" in res[6]
        assert startup_fc.model is None


def test_ui_pipeline_uses_archived_memory_news_when_live_feeds_empty(
    mock_ohlcv_dataframe, tmp_path, monkeypatch
):
    """
    Regression test for Gate 2A Blocker 1:
    With save_memory=True and explicit as_of=utc_now_iso(), previously archived
    MemoryStore news articles are incorporated even when live feeds return empty.
    """
    db_path = tmp_path / "archived_news.db"
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    recent_pub = (datetime.now(timezone.utc) - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with MemoryStore(db_path) as store:
        store.upsert_news_articles(
            [
                {
                    "article_id": "archived-aapl-1",
                    "ticker": "AAPL",
                    "title": "Archived AAPL blockbuster earnings beat",
                    "source": "ArchivedWire",
                    "url": "https://example.com/aapl-archived",
                    "published_at": recent_pub,
                    "fetched_at": recent_pub,
                    "sentiment_score": 0.85,
                    "sentiment_label": "BULLISH",
                    "event_tags": ["EARNINGS"],
                }
            ]
        )

    df = mock_ohlcv_dataframe.copy()
    df.attrs["currency"] = "USD"
    clf, fc = _train_temp_models(df, tmp_path, ticker="AAPL")
    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    with patch("app.MarketDataFetcher.fetch_full_history", return_value=df), patch(
        "src.data.news_engine.NewsEngine._fetch_yfinance_news", return_value=([], None)
    ), patch(
        "src.data.news_engine.NewsEngine._fetch_rss_feed", return_value=([], None)
    ):
        res_8 = app._ui_analyze_chart_pipeline(
            None,
            "AAPL",
            "1d",
            [],
            full_history=True,
            save_memory=True,
            news_enabled=True,
        )

    assert "Archived AAPL blockbuster earnings beat" in res_8[7]
    assert "BULLISH" in res_8[7]
    assert "Bounded news adjustment applied" in res_8[7]
    with MemoryStore(db_path) as store:
        preds = store.list_predictions(limit=5)
    assert len(preds) == 1
    assert preds[0]["news_context"]["coverage_count"] == 1
    assert preds[0]["news_context"]["news_adjustment_applied"]["applied"] is True


