"""
End-to-End Black-Box Acceptance Suite (R1-R4).

Validates every acceptance criterion from ORIGINAL_REQUEST.md / SPEC.md offline
using mocked network/yfinance/RSS/OCR dependencies and tmp_path storage, with
zero writes to real models/ or data/stockpred.db.
"""

from __future__ import annotations

import io
import json
import math
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app
from src.config import CONTEXT_FEATURE_COLS, FEATURE_SCHEMA_V4, SIGNAL_LABELS
from src.data.anomaly_detector import summarize_historical_shocks
from src.data.fetcher import MarketDataFetcher
from src.data.indicators import TechnicalIndicatorEngine
from src.data.news_engine import NewsEngine
from src.models._integrity import verify_sha256_sidecar
from src.models.consensus import apply_news_sentiment_adjustment
from src.models.forecaster import TORCH_AVAILABLE, PriceTrajectoryForecaster
from src.models.rl_agent import DQNTradingAgent
from src.models.self_learning import PredictionEvaluator, SelfLearningPipeline
from src.models.signal_classifier import SignalClassifier
from src.storage.memory_store import MemoryStore


def _make_synthetic_ohlcv(
    start: str = "2024-01-01",
    periods: int = 320,
    freq: str = "B",
    base_price: float = 100.0,
    seed: int = 42,
    zero_volume: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq=freq)
    rets = rng.normal(0.0005, 0.014, periods)
    close = base_price * np.cumprod(1.0 + rets)
    close = np.maximum(close, 5.0)
    vol = np.zeros(periods, dtype=np.int64) if zero_volume else rng.integers(100_000, 4_000_000, periods)
    return pd.DataFrame(
        {
            "Open": close * (1.0 - rng.uniform(-0.004, 0.004, periods)),
            "High": close * 1.015,
            "Low": close * 0.985,
            "Close": close,
            "Adj Close": close,
            "Volume": vol,
        },
        index=dates,
    )


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._buf.close()


# ── R1: Full History, International Markets, Split-Safe Cache & Short-IPO ────


@pytest.mark.parametrize(
    ("ticker", "currency", "freq", "use_history_fallback"),
    [
        ("RELIANCE.NS", "INR", "B", False),
        ("AZN.L", "GBP", "B", False),
        ("7203.T", "JPY", "B", True),
        ("SAP.DE", "EUR", "B", False),
        ("BTC-USD", "USD", "D", False),
    ],
)
def test_r1_full_history_international_markets_and_split_safe_cache(
    ticker: str,
    currency: str,
    freq: str,
    use_history_fallback: bool,
    tmp_path,
) -> None:
    """
    Acceptance R1a: International suffixes (.NS, .L, .T, .DE) and crypto (BTC-USD)
    fetch period='max' with Ticker.history fallback, currency tagging, split-safe
    overlap disk cache invalidation, and clean v4_context indicator engineering.
    """
    MarketDataFetcher.clear_cache()
    full_df = _make_synthetic_ohlcv(
        start="2020-01-01",
        periods=600,
        freq=freq,
        base_price=1500.0 if currency in ("INR", "JPY") else 120.0,
        seed=abs(hash(ticker)) % 1000,
    )
    split_adjusted_df = full_df.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        split_adjusted_df[col] = split_adjusted_df[col] * 0.5  # retroactive 2-for-1 split

    dl_calls: list[dict[str, Any]] = []
    phase = {"split": False}

    def fake_download(**kwargs):
        dl_calls.append(dict(kwargs))
        if use_history_fallback and kwargs.get("period") == "max" and not phase["split"]:
            return pd.DataFrame()
        src = split_adjusted_df if phase["split"] else full_df
        if "start" in kwargs:
            return src.loc[src.index >= pd.Timestamp(kwargs["start"])].copy()
        return src.copy()

    def fake_history(**kwargs):
        src = split_adjusted_df if phase["split"] else full_df
        if "start" in kwargs:
            return src.loc[src.index >= pd.Timestamp(kwargs["start"])].copy()
        return src.copy()

    fake_ticker_obj = SimpleNamespace(
        fast_info={"currency": currency},
        info={"shortName": f"{ticker} Corp"},
        history=fake_history,
    )

    cache_dir = tmp_path / "ohlcv_cache"
    with patch("src.data.fetcher.yf.download", side_effect=fake_download), patch(
        "src.data.fetcher.yf.Ticker", return_value=fake_ticker_obj
    ):
        loaded = MarketDataFetcher.fetch_full_history(
            ticker=ticker, interval="1d", use_disk_cache=True, cache_dir=cache_dir
        )
        assert not loaded.empty
        assert len(loaded) == len(full_df)
        assert loaded.attrs["currency"] == currency
        assert dl_calls[0]["period"] == "max"

        # Warm cache hit avoids extra download calls
        calls_before_hit = len(dl_calls)
        cached = MarketDataFetcher.fetch_full_history(
            ticker=ticker, interval="1d", use_disk_cache=True, cache_dir=cache_dir
        )
        assert len(dl_calls) == calls_before_hit
        assert len(cached) == len(full_df)

        # Force stale cache + retroactive split adjustment -> overlap mismatch triggers full max re-fetch
        csv_path, meta_path = MarketDataFetcher._disk_cache_paths(cache_dir, ticker, "1d")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fetched_at"] = time.time() - (24 * 3600)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        phase["split"] = True

        reloaded = MarketDataFetcher.fetch_full_history(
            ticker=ticker, interval="1d", use_disk_cache=True, cache_dir=cache_dir
        )
        assert np.isclose(float(reloaded["Adj Close"].iloc[-1]), float(split_adjusted_df["Adj Close"].iloc[-1]))
        assert any(c.get("period") == "max" for c in dl_calls[calls_before_hit:])

    proc_df = TechnicalIndicatorEngine.add_all_indicators(
        loaded, interval="1d", ticker=ticker, adaptive_warmup=True
    )
    assert not proc_df.empty
    assert set(CONTEXT_FEATURE_COLS).issubset(proc_df.columns)
    assert np.isfinite(proc_df[CONTEXT_FEATURE_COLS].to_numpy(dtype=np.float64)).all()


@pytest.mark.parametrize("raw_rows", [85, 140, 195])
def test_r1_short_ipo_adaptive_warmup_end_to_end(raw_rows: int, tmp_path) -> None:
    """
    Acceptance R1b: Short-IPO histories (60..199 rows) run cleanly with
    adaptive_warmup=True end-to-end through SignalClassifier and PriceTrajectoryForecaster.
    """
    ipo_df = _make_synthetic_ohlcv(start="2025-06-01", periods=raw_rows, freq="B", seed=raw_rows)
    # Default adaptive_warmup=False preserves legacy <200 empty behavior
    assert TechnicalIndicatorEngine.add_all_indicators(ipo_df, interval="1d", ticker="NEWIPO").empty

    proc = TechnicalIndicatorEngine.add_all_indicators(
        ipo_df, interval="1d", ticker="NEWIPO", adaptive_warmup=True
    )
    assert not proc.empty
    assert str(proc.attrs.get("warmup_mode", "")).startswith("adaptive_")
    assert np.isfinite(proc[CONTEXT_FEATURE_COLS].to_numpy(dtype=np.float64)).all()

    clf = SignalClassifier(
        model_path=tmp_path / f"ipo_clf_{raw_rows}.pkl",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="hist_gb",
    )
    clf.train(proc, forward_periods=5, ticker="NEWIPO", interval="1d", save=False)
    sig = clf.predict_signal(proc)
    assert sig["signal_class"] in SIGNAL_LABELS
    assert math.isclose(sum(sig["class_probabilities"].values()), 100.0, abs_tol=0.25)

    fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / f"ipo_fc_{raw_rows}.pth",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="auto",
        device="cpu",
    )
    meta = fc.train(proc, ticker="NEWIPO", interval="1d", save=False)
    assert meta["backend"] in ("quantile_gb", "sklearn", "dl")
    traj = fc.forecast_trajectory(proc, interval="1d", ticker="NEWIPO")
    assert len(traj["forecast_prices"]) == 14
    for lo, mid, hi in zip(traj["lower_bounds"], traj["forecast_prices"], traj["upper_bounds"]):
        assert lo <= mid <= hi


# ── R2: Multi-Feed News, Causal UTC Alignment, Shocks & Bounded Adjustment ──


def test_r2_news_causal_alignment_shocks_and_bounded_adjustment_e2e(tmp_path) -> None:
    """
    Acceptance R2: Multi-feed NewsEngine archives articles in MemoryStore, rejects
    future-skewed articles, enforces exchange-aware published_at <= bar_close_utc,
    computes causal v4_context shock features, and applies bounded post-model news adjustment.
    """
    db_path = tmp_path / "r2_news.db"
    now_utc = datetime.now(timezone.utc).replace(microsecond=0)
    bar_day = (now_utc - timedelta(days=2)).date()

    # Published at 12:00Z on bar_day -> BEFORE US close (21:00Z) but AFTER Tokyo close (06:00Z)
    midday_pub = f"{bar_day.isoformat()}T12:00:00Z"
    early_pub = f"{bar_day.isoformat()}T04:00:00Z"
    future_pub = (now_utc + timedelta(hours=3)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    midday_rfc = datetime.fromisoformat(midday_pub.replace("Z", "+00:00")).strftime(
        "%a, %d %b %Y %H:%M:%S GMT"
    )

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Market Feed</title>
      <item>
        <title>Toyota surges on record profit and strong guidance</title>
        <link>https://example.com/toyota-surge</link>
        <pubDate>{midday_rfc}</pubDate>
        <source>Reuters</source>
      </item>
      <item>
        <title>Future leaked headline must be discarded</title>
        <link>https://example.com/future-leak</link>
        <pubDate>{future_pub}</pubDate>
        <source>LeakWire</source>
      </item>
    </channel></rss>""".encode("utf-8")

    # Verify XML stays well-formed
    ET.fromstring(rss_xml)

    fake_yf_ticker = SimpleNamespace(
        info={"shortName": "Toyota Motor"},
        news=[
            {
                "title": "Toyota beats quarterly expectations with steady margin recovery",
                "publisher": "Yahoo Finance",
                "link": "https://example.com/toyota-yf",
                "providerPublishTime": int(
                    datetime.fromisoformat(early_pub.replace("Z", "+00:00")).timestamp()
                ),
            }
        ],
    )

    def fake_urlopen(req, timeout=5.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "news.google.com" in url:
            return _FakeHTTPResponse(rss_xml)
        raise OSError("Simulated Yahoo RSS timeout")

    with MemoryStore(db_path) as store:
        engine = NewsEngine(store=store, backend="lexicon")
        with patch("src.data.news_engine.yf.Ticker", return_value=fake_yf_ticker), patch(
            "src.data.news_engine.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            res = engine.fetch_and_score("7203.T", max_items=20)

        assert res["coverage_count"] == 2
        assert res["sentiment_score"] > 0.15
        assert res["sentiment_label"] == "BULLISH"
        assert "yfinance" in res["sources_used"]
        assert "google_news_rss" in res["sources_used"]
        assert all("Future leaked" not in a["title"] for a in res["articles"])

        # Causal cutoff check: at Tokyo close (06:00Z) on bar_day, only 04:00Z article is visible
        tokyo_ctx = store.get_news_context_as_of("7203.T", as_of=f"{bar_day.isoformat()}T06:00:00Z")
        assert tokyo_ctx["coverage_count"] == 1
        assert tokyo_ctx["articles"][0]["published_at"] == early_pub

        # At US close (21:00Z) on same bar_day, both articles would be visible
        late_ctx = store.get_news_context_as_of("7203.T", as_of=f"{bar_day.isoformat()}T21:00:00Z")
        assert late_ctx["coverage_count"] == 2

        # Build OHLCV ending on bar_day + 1 with an early Open==0 bar and a shock bar
        raw = _make_synthetic_ohlcv(
            start=(bar_day - timedelta(days=248)).isoformat(),
            periods=250,
            freq="D",
            seed=19,
        )
        raw.iloc[0, raw.columns.get_loc("Open")] = 0.0  # legacy zero-open guard
        shock_idx = 220
        raw.iloc[shock_idx, raw.columns.get_loc("Close")] *= 0.88
        raw.iloc[shock_idx, raw.columns.get_loc("Adj Close")] *= 0.88
        raw.iloc[shock_idx, raw.columns.get_loc("Low")] *= 0.87
        raw.iloc[shock_idx, raw.columns.get_loc("Volume")] *= 12

        proc = TechnicalIndicatorEngine.add_all_indicators(
            raw,
            interval="1d",
            ticker="7203.T",
            adaptive_warmup=False,
            news_df=late_ctx["news_df"],
        )
        assert not proc.empty
        assert np.isfinite(proc[CONTEXT_FEATURE_COLS].to_numpy(dtype=np.float64)).all()
        assert (proc["Gap_Shock"].abs() <= 0.5).all()
        assert np.isclose(float(proc.loc[pd.Timestamp(bar_day), "News_Coverage_Count"]), np.log1p(1))
        assert np.isclose(
            float(proc.loc[pd.Timestamp(bar_day + timedelta(days=1)), "News_Coverage_Count"]),
            np.log1p(2),
        )

        shocks = summarize_historical_shocks(proc, top_k=5)
        assert len(shocks) >= 1
        assert shocks[0]["shock_score"] != 0.0
        assert shocks[0]["driver_tag"] in {
            "HIGH_VOLUME_SURGE",
            "GAP_UP_SURGE",
            "GAP_UP_BREAKOUT",
            "GAP_DOWN_SELLOFF",
            "VOLATILITY_SPIKE",
        }

    # Bounded post-model adjustment check
    base_sig = {
        "signal_class": 2,
        "signal_label": "NEUTRAL / HOLD",
        "confidence_score": 45.0,
        "class_probabilities": {
            "STRONG SELL": 10.0,
            "SELL": 20.0,
            "NEUTRAL / HOLD": 45.0,
            "BUY": 15.0,
            "STRONG BUY": 10.0,
        },
    }
    base_traj = {
        "last_observed_price": 100.0,
        "forecast_prices": [100.0 + 0.1 * i for i in range(1, 15)],
        "upper_bounds": [102.0 + 0.1 * i for i in range(1, 15)],
        "lower_bounds": [98.0 + 0.1 * i for i in range(1, 15)],
    }
    adj = apply_news_sentiment_adjustment(base_sig, base_traj, res)
    meta = adj["news_adjustment_applied"]
    assert meta["applied"] is True
    assert abs(meta["prob_shift_pct"]) <= 8.0 + 1e-6
    assert abs(meta["drift_shift_pct"]) <= 1.0 + 1e-6
    assert math.isclose(sum(adj["signal_res"]["class_probabilities"].values()), 100.0, abs_tol=0.1)

    noop = apply_news_sentiment_adjustment(base_sig, base_traj, {"coverage_count": 0, "sentiment_score": 0.9})
    assert noop["news_adjustment_applied"]["applied"] is False


# ── R3: Chart-Image & Ticker Persistence + Settlement + Self-Learning Loop ───


def test_r3_persistence_settlement_and_gated_self_learning_e2e(tmp_path, monkeypatch) -> None:
    """
    Acceptance R3:
      - app._ui_analyze_chart_pipeline persists both source='ticker' and source='chart_image'
        with required metadata, news_context_json, and anomaly_context_json to tmp_path DB.
      - PredictionEvaluator.settle_due_predictions() settles signal_5bar & trajectory_14bar
        outcomes idempotently and categorizes errors.
      - SelfLearningPipeline.run_gated_update() promotes improved candidates and rejects
        regressive candidates without modifying baseline artifacts or degrading OOS metrics.
    """
    db_path = tmp_path / "r3_memory.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app, "SQLITE_DB_PATH", str(db_path))

    raw_df = _make_synthetic_ohlcv(start="2024-06-01", periods=340, freq="B", base_price=180.0, seed=77)
    raw_df.attrs["currency"] = "EUR"
    proc_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval="1d", ticker="SAP.DE", adaptive_warmup=True
    )

    clf = SignalClassifier(
        model_path=models_dir / "signal_classifier.pkl",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="hist_gb",
    )
    clf.train(proc_df, forward_periods=5, ticker="SAP.DE", interval="1d", save=True)
    fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=models_dir / "dl_forecaster.pth",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="quantile_gb",
        device="cpu",
    )
    fc.train(proc_df, ticker="SAP.DE", interval="1d", save=True)

    monkeypatch.setattr(app, "classifier", clf)
    monkeypatch.setattr(app, "forecaster", fc)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mock_news = {
        "ticker": "SAP.DE",
        "articles": [
            {
                "article_id": "sap-1",
                "ticker": "SAP.DE",
                "title": "SAP expands cloud backlog and raises full-year outlook",
                "source": "Reuters",
                "url": "https://example.com/sap-cloud",
                "published_at": now_iso,
                "sentiment_score": 0.65,
                "sentiment_label": "BULLISH",
                "event_tags": ["GUIDANCE"],
            }
        ],
        "news_df": pd.DataFrame(
            {"published_at": pd.to_datetime([now_iso], utc=True), "sentiment_score": [0.65]}
        ),
        "sentiment_score": 0.65,
        "sentiment_label": "BULLISH",
        "coverage_count": 1,
        "sources_used": ["google_news_rss"],
        "errors": [],
    }
    live_px = float(raw_df["Adj Close"].iloc[-1])
    dummy_img = np.zeros((48, 48, 3), dtype=np.uint8)

    with patch("app.MarketDataFetcher.fetch_full_history", return_value=raw_df), patch(
        "app.NewsEngine.fetch_and_score", return_value=mock_news
    ):
        # 1. Ticker source
        app._ui_analyze_chart_pipeline(
            None, "SAP.DE", "1d", [], full_history=True, save_memory=True, news_enabled=True
        )
        # 2. Chart-image source (clean OCR)
        with patch(
            "app._run_gpu_ocr",
            return_value={
                "ticker": "SAP.DE",
                "timeframe": "1d",
                "observed_price": live_px * 1.005,
                "confidence_score": 0.91,
                "fallback_used": False,
                "raw_text": ["SAP.DE", "1D"],
            },
        ):
            app._ui_analyze_chart_pipeline(
                dummy_img, "AUTO-DETECT", "AUTO-DETECT", [], full_history=True, save_memory=True, news_enabled=True
            )
        # 3. Stale chart-image (>5% price diff) persists with contaminated=1
        with patch(
            "app._run_gpu_ocr",
            return_value={
                "ticker": "SAP.DE",
                "timeframe": "1d",
                "observed_price": live_px * 1.25,
                "confidence_score": 0.91,
                "fallback_used": False,
                "raw_text": ["SAP.DE", "1D"],
            },
        ):
            app._ui_analyze_chart_pipeline(
                dummy_img, "AUTO-DETECT", "AUTO-DETECT", [], full_history=True, save_memory=True, news_enabled=True
            )

    with MemoryStore(db_path) as store:
        persisted = store.list_predictions(limit=10)
        assert len(persisted) == 3
        sources = {p["source"] for p in persisted}
        assert sources == {"ticker", "chart_image"}
        clean_persisted = [p for p in persisted if p["contaminated"] == 0]
        contam_persisted = [p for p in persisted if p["contaminated"] == 1]
        assert len(clean_persisted) == 2
        assert len(contam_persisted) == 1
        assert contam_persisted[0]["source"] == "chart_image"
        for rec in persisted:
            assert rec["ticker"] == "SAP.DE"
            assert rec["created_at"].endswith("Z")
            assert rec["target_date"].endswith("Z")
            assert rec["predicted_price"] > 0.0
            assert rec["predicted_direction"] in ("BULLISH", "BEARISH", "NEUTRAL")
            assert isinstance(rec["news_context"], dict) and rec["news_context_json"]
            assert isinstance(rec["anomaly_context"], dict) and rec["anomaly_context_json"]

        # Seed 5 due non-contaminated historical predictions + 1 contaminated prediction
        for idx, anchor_pos in enumerate([210, 225, 240, 255, 270, 280]):
            anchor_ts = pd.Timestamp(raw_df.index[anchor_pos])
            sig_ts = pd.Timestamp(raw_df.index[anchor_pos + 5])
            traj_ts = pd.Timestamp(raw_df.index[anchor_pos + 14])
            obs_px = float(raw_df["Adj Close"].iloc[anchor_pos])
            store.save_prediction(
                source="chart_image" if idx == 5 else "ticker",
                ticker="SAP.DE",
                currency="EUR",
                interval="1d",
                signal_horizon_bars=5,
                signal_target_date=f"{sig_ts.strftime('%Y-%m-%d')}T16:30:00Z",
                horizon_bars=14,
                anchor_date=f"{anchor_ts.strftime('%Y-%m-%d')}T16:30:00Z",
                target_date=f"{traj_ts.strftime('%Y-%m-%d')}T16:30:00Z",
                observed_price=obs_px,
                predicted_price=obs_px * 1.03,
                predicted_return_pct=3.0,
                predicted_direction="BULLISH",
                signal_class=3,
                signal_label="BUY",
                confidence_score=65.0,
                model_version="acceptance:v4",
                feature_schema=FEATURE_SCHEMA_V4,
                predicted_trajectory=[obs_px * (1.0 + 0.002 * step) for step in range(1, 15)],
                news_context={"sentiment_score": 0.2, "coverage_count": 1},
                anomaly_context={"Event_Shock_Score": 0.0},
                contaminated=1 if idx == 5 else 0,
            )

        as_of_iso = f"{pd.Timestamp(raw_df.index[310]).strftime('%Y-%m-%d')}T23:59:59Z"
        mock_fetcher = SimpleNamespace(fetch_full_history=lambda ticker, interval="1d", **kw: raw_df)
        evaluator = PredictionEvaluator(store=store, fetcher=mock_fetcher)
        settle_stats = evaluator.settle_due_predictions(as_of=as_of_iso)
        assert settle_stats["fully_settled"] == 6
        assert settle_stats["settled_outcomes"] == 12  # 6 * (signal_5bar + trajectory_14bar)

        # Idempotency: second pass settles zero new outcomes
        repeat_stats = evaluator.settle_due_predictions(as_of=as_of_iso)
        assert repeat_stats["settled_outcomes"] == 0

        settled_clean = store.get_settled_outcomes(non_contaminated_only=True, limit=100)
        assert len(settled_clean) == 10  # 5 clean * 2 horizons; contaminated excluded
        allowed_cats = {"HIT", "MAGNITUDE_MISS", "SHOCK_REVERSAL", "REGIME_SHIFT", "DIRECTION_MISS"}
        assert all(o["error_category"] in allowed_cats for o in settled_clean)

        # Case A: Improved candidate promotes cleanly and writes verified .sha256 sidecars
        pipeline = SelfLearningPipeline(store=store, models_dir=models_dir, fetcher=mock_fetcher)
        with patch.object(
            SignalClassifier,
            "evaluate_on_df",
            side_effect=[
                {"sharpe_ratio": -0.5, "oos_balanced_accuracy": 0.30, "oos_accuracy": 0.30},
                {"sharpe_ratio": 1.15, "oos_balanced_accuracy": 0.48, "oos_accuracy": 0.50},
            ],
        ), patch(
            "src.models.self_learning.WalkForwardValidator.run",
            side_effect=[
                {"status": "ok", "summary": {"mean_sharpe_ratio": -0.4}},
                {"status": "ok", "summary": {"mean_sharpe_ratio": 0.9}},
            ],
        ), patch.object(
            PriceTrajectoryForecaster,
            "evaluate_on_df",
            side_effect=[
                {"rmse": 12.0, "directional_accuracy_pct": 48.0},
                {"rmse": 6.5, "directional_accuracy_pct": 62.0},
            ],
        ):
            promo_res = pipeline.run_gated_update(tickers=["SAP.DE"], min_settled=5, device="cpu")

        assert promo_res["promoted"] is True
        assert promo_res["status"] == "promoted"
        assert verify_sha256_sidecar(models_dir / "signal_classifier.pkl")
        fc_artifact = (
            models_dir / "dl_forecaster.pth"
            if (models_dir / "dl_forecaster.pth").is_file()
            else models_dir / "dl_forecaster.pkl"
        )
        assert verify_sha256_sidecar(fc_artifact)

        # Snapshot promoted bytes to assert strict non-modification on rejection
        clf_bytes_before = (models_dir / "signal_classifier.pkl").read_bytes()
        fc_bytes_before = fc_artifact.read_bytes()

        # Case B: Regressive candidate is rejected and baseline checkpoints stay intact
        with patch.object(
            SignalClassifier,
            "evaluate_on_df",
            side_effect=[
                {"sharpe_ratio": 1.15, "oos_balanced_accuracy": 0.48, "oos_accuracy": 0.50},
                {"sharpe_ratio": -0.9, "oos_balanced_accuracy": 0.25, "oos_accuracy": 0.25},
            ],
        ), patch(
            "src.models.self_learning.WalkForwardValidator.run",
            side_effect=[
                {"status": "ok", "summary": {"mean_sharpe_ratio": 0.9}},
                {"status": "ok", "summary": {"mean_sharpe_ratio": -1.1}},
            ],
        ), patch.object(
            PriceTrajectoryForecaster,
            "evaluate_on_df",
            side_effect=[
                {"rmse": 6.5, "directional_accuracy_pct": 62.0},
                {"rmse": 15.0, "directional_accuracy_pct": 40.0},
            ],
        ):
            rej_res = pipeline.run_gated_update(tickers=["SAP.DE"], min_settled=5, device="cpu")

        assert rej_res["promoted"] is False
        assert rej_res["status"] == "rejected_regression"
        assert (models_dir / "signal_classifier.pkl").read_bytes() == clf_bytes_before
        assert fc_artifact.read_bytes() == fc_bytes_before

        summary = store.get_learning_summary()
        assert len(summary["recent_model_updates"]) == 2
        assert summary["recent_model_updates"][0]["promoted"] == 0
        assert summary["recent_model_updates"][1]["promoted"] == 1


# ── R4: Hardware Compatibility & 4GB VRAM Guard ──────────────────────────────


def test_r4_hardware_cuda_cpu_fallback_and_4gb_vram_limits(tmp_path, monkeypatch) -> None:
    """
    Acceptance R4: PriceTrajectoryForecaster(..., device='cuda') and
    DQNTradingAgent(..., device='cuda') gracefully fall back to CPU when CUDA is
    unavailable and enforce batch_size <= 32 / hidden_size <= 64 4GB VRAM caps.
    """
    if not TORCH_AVAILABLE:
        pytest.skip("PyTorch not installed in environment")

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    raw_df = _make_synthetic_ohlcv(start="2024-01-01", periods=310, freq="B", seed=99)
    proc_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval="1d", ticker="MSFT", adaptive_warmup=True
    )

    fc = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "r4_fc.pth",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="dl",
        device="cuda",
    )
    assert fc._get_device().type == "cpu"
    assert fc._effective_batch_size() <= 32
    assert fc._effective_hidden_size() <= 64
    assert fc._model_config["hidden_size"] <= 64

    # Train briefly on CPU fallback and verify artifact + forecast
    monkeypatch.setattr(fc, "MAX_EPOCHS", 2)
    monkeypatch.setattr(fc, "MC_PASSES", 2)
    fc_meta = fc.train(proc_df, ticker="MSFT", interval="1d", save=True)
    assert fc_meta["backend"] == "dl"
    assert verify_sha256_sidecar(tmp_path / "r4_fc.pth")
    traj = fc.forecast_trajectory(proc_df, interval="1d", ticker="MSFT")
    assert len(traj["forecast_prices"]) == 14

    rl = DQNTradingAgent(
        model_path=tmp_path / "r4_rl.pth",
        feature_schema=FEATURE_SCHEMA_V4,
        hidden_dim=256,  # oversized request must be clamped to <= 64
        device="cuda",
    )
    assert rl.device.type == "cpu"
    assert rl.hidden_dim <= 64

    rl_meta = rl.train(proc_df, episodes=2, batch_size=128, ticker="MSFT", interval="1d", save=True)
    assert rl_meta["hidden_dim"] <= 64
    assert verify_sha256_sidecar(tmp_path / "r4_rl.pth")
    rl_eval = rl.evaluate_on_df(proc_df.tail(30), interval="1d", ticker="MSFT")
    assert math.isfinite(float(rl_eval["sharpe_ratio"]))
