"""Offline unit and integration tests for Financial News Engine & SQLite MemoryStore."""

from __future__ import annotations

import io
import math
import sqlite3
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict

import pandas as pd
import pytest

import yfinance as yf
from src.data.news_engine import FinancialLexiconScorer, NewsEngine
from src.storage.memory_store import MemoryStore, normalize_utc_iso


def _make_prediction_payload(**overrides: Any) -> Dict[str, Any]:
    base = {
        "created_at": "2026-12-01T21:00:00Z",
        "source": "ticker",
        "ticker": "AAPL",
        "currency": "USD",
        "interval": "1d",
        "signal_horizon_bars": 5,
        "signal_target_date": "2026-12-08T21:00:00Z",
        "horizon_bars": 14,
        "anchor_date": "2026-12-01T21:00:00Z",
        "target_date": "2026-12-21T21:00:00Z",
        "observed_price": 200.0,
        "predicted_price": 210.0,
        "predicted_return_pct": 5.0,
        "predicted_direction": "UP",
        "signal_class": 3,
        "signal_label": "BUY",
        "confidence_score": 0.72,
        "model_version": "v0.5.0-test",
        "feature_schema": "v4_context",
        "predicted_trajectory": [201.0, 203.0, 205.0, 210.0],
        "news_context": {"sentiment_score": 0.25, "coverage_count": 3},
        "anomaly_context": {"event_shock_score": 0.0},
        "ocr_metadata": None,
        "contaminated": 0,
        "status": "PENDING",
    }
    base.update(overrides)
    return base


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._buf.close()


# ── MemoryStore Schema, Timestamps & Constraints ─────────────────────────────


def test_memory_store_schema_wal_and_constraints(tmp_path) -> None:
    db_file = tmp_path / "memory.db"
    with MemoryStore(db_path=db_file) as store:
        mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = store._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(fk) == 1

        meta = store._conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert meta is not None
        assert meta[0] == "1"

        tables = {
            row[0]
            for row in store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {
            "schema_meta",
            "news_articles",
            "predictions",
            "prediction_outcomes",
            "model_updates",
        }.issubset(tables)

        # CHECK constraint on source
        with pytest.raises(ValueError):
            store.save_prediction(_make_prediction_payload(source="invalid_source"))

        # Direct SQL CHECK enforcement on predictions.contaminated & status
        with pytest.raises(sqlite3.IntegrityError):
            store._conn.execute(
                """
                INSERT INTO predictions (
                    created_at, source, ticker, currency, interval,
                    signal_horizon_bars, signal_target_date, horizon_bars,
                    anchor_date, target_date, observed_price, predicted_price,
                    predicted_return_pct, predicted_direction, signal_class,
                    signal_label, confidence_score, model_version, feature_schema,
                    predicted_trajectory_json, news_context_json, anomaly_context_json,
                    contaminated, status
                ) VALUES (
                    '2026-12-01T21:00:00Z', 'ticker', 'AAPL', 'USD', '1d',
                    5, '2026-12-08T21:00:00Z', 14,
                    '2026-12-01T21:00:00Z', '2026-12-21T21:00:00Z', 100.0, 105.0,
                    5.0, 'UP', 3, 'BUY', 0.7, 'v1', 'v4_context',
                    '[]', '{}', '{}', 2, 'PENDING'
                )
                """
            )


def test_normalize_utc_iso_variants() -> None:
    assert normalize_utc_iso(datetime(2026, 5, 1, 14, 30, 5)) == "2026-05-01T14:30:05Z"
    tz_plus_530 = timezone(timedelta(hours=5, minutes=30))
    assert (
        normalize_utc_iso(datetime(2026, 5, 1, 15, 30, 0, tzinfo=tz_plus_530))
        == "2026-05-01T10:00:00Z"
    )
    assert normalize_utc_iso("2026-05-01") == "2026-05-01T00:00:00Z"
    assert normalize_utc_iso("2026-05-01T16:30:00+02:00") == "2026-05-01T14:30:00Z"
    assert normalize_utc_iso(pd.Timestamp("2026-05-01 21:00:00")) == "2026-05-01T21:00:00Z"
    with pytest.raises(ValueError):
        normalize_utc_iso(None)
    with pytest.raises(ValueError):
        normalize_utc_iso("   ")


# ── Prediction CRUD, Dual-Horizon Settlement & Thread Safety ─────────────────


def test_prediction_lifecycle_idempotent_settlement_and_expiry(tmp_path) -> None:
    db_file = tmp_path / "lifecycle.db"
    with MemoryStore(db_path=db_file) as store:
        pid1 = store.save_prediction(_make_prediction_payload(ticker="aapl", source="ticker"))
        pid2 = store.save_prediction(
            _make_prediction_payload(
                ticker="7203.T",
                currency="JPY",
                source="chart_image",
                contaminated=1,
                ocr_metadata={"ocr_confidence": 0.9, "ocr_price": 2500.0},
            )
        )
        pid3 = store.save_prediction(
            _make_prediction_payload(
                ticker="SAP.DE",
                currency="EUR",
                signal_target_date="2026-10-01T16:30:00Z",
                target_date="2026-10-15T16:30:00Z",
            )
        )

        rec1 = store.get_prediction(pid1)
        assert rec1 is not None
        assert rec1["ticker"] == "AAPL"
        assert rec1["status"] == "PENDING"
        assert rec1["predicted_trajectory"] == [201.0, 203.0, 205.0, 210.0]

        img_list = store.list_predictions(source="chart_image")
        assert len(img_list) == 1
        assert img_list[0]["id"] == pid2
        assert img_list[0]["currency"] == "JPY"
        assert img_list[0]["contaminated"] == 1

        # At 2026-12-10, signal_5bar is due for pid1 & pid2, and both horizons due for pid3
        due_mid = store.get_due_predictions(as_of="2026-12-10T00:00:00Z")
        due_map = {d["id"]: d["due_horizons"] for d in due_mid}
        assert due_map[pid1] == ["signal_5bar"]
        assert due_map[pid2] == ["signal_5bar"]
        assert due_map[pid3] == ["signal_5bar", "trajectory_14bar"]

        # Record signal_5bar outcome -> PARTIALLY_SETTLED
        outcome_5 = {
            "actual_date": "2026-12-08T21:00:00Z",
            "actual_price": 204.0,
            "actual_return_pct": 2.0,
            "abs_price_error": 6.0,
            "pct_price_error": 2.94,
            "directional_hit": 1,
            "error_category": "HIT",
            "miss_analysis": {"note": "on track"},
        }
        assert store.record_outcome(pid1, "signal_5bar", outcome_5) is True
        # Second identical call is idempotent (ON CONFLICT DO NOTHING)
        assert (
            store.record_outcome(
                pid1,
                "signal_5bar",
                {**outcome_5, "actual_price": 999.0, "error_category": "DIRECTION_MISS"},
            )
            is False
        )
        rec1_mid = store.get_prediction(pid1)
        assert rec1_mid["status"] == "PARTIALLY_SETTLED"
        assert rec1_mid["outcomes"]["signal_5bar"]["actual_price"] == 204.0

        # Record trajectory_14bar outcome -> SETTLED
        outcome_14 = {
            "actual_date": "2026-12-21T21:00:00Z",
            "actual_price": 195.0,
            "actual_return_pct": -2.5,
            "abs_price_error": 15.0,
            "pct_price_error": 7.69,
            "directional_hit": 0,
            "error_category": "DIRECTION_MISS",
            "miss_analysis": {"regime": "reversal"},
        }
        assert store.record_outcome(pid1, "trajectory_14bar", outcome_14) is True
        rec1_done = store.get_prediction(pid1)
        assert rec1_done["status"] == "SETTLED"

        # Mark pid2 EXPIRED and pid3 ERROR
        assert store.mark_prediction_status(pid2, "EXPIRED", note="missing market feed >30d")
        assert store.mark_prediction_status(pid3, "ERROR", note="corrupt anchor")
        assert store.get_prediction(pid2)["anomaly_context"]["status_note"] == "missing market feed >30d"

        # No predictions remain due
        assert store.get_due_predictions(as_of="2026-12-30T00:00:00Z") == []

        # Model update log + learning summary
        uid = store.log_model_update(
            trigger_reason="test_run",
            settled_count=2,
            baseline_sharpe=0.5,
            candidate_sharpe=0.8,
            baseline_bal_acc=0.52,
            candidate_bal_acc=0.58,
            baseline_rmse=3.5,
            candidate_rmse=3.1,
            promoted=True,
            details={"run_id": "unit-1"},
        )
        assert uid > 0

        summary = store.get_learning_summary()
        assert summary["total_predictions"] == 3
        assert summary["contaminated_count"] == 1
        assert summary["counts_by_status"]["SETTLED"] == 1
        assert summary["counts_by_status"]["EXPIRED"] == 1
        assert summary["counts_by_status"]["ERROR"] == 1
        assert summary["counts_by_source"]["ticker"] == 2
        assert summary["counts_by_source"]["chart_image"] == 1
        assert summary["settled_outcomes_count"] == 2
        assert summary["directional_hit_rate"] == pytest.approx(0.5)
        assert summary["mean_abs_error"] == pytest.approx(10.5)
        assert summary["error_category_breakdown"] == {"HIT": 1, "DIRECTION_MISS": 1}
        assert len(summary["recent_model_updates"]) == 1
        assert summary["recent_model_updates"][0]["promoted"] == 1
        assert summary["recent_model_updates"][0]["details"]["run_id"] == "unit-1"


def test_memory_store_concurrent_writes(tmp_path) -> None:
    db_file = tmp_path / "concurrent.db"
    with MemoryStore(db_path=db_file) as store:
        def _worker(idx: int) -> int:
            return store.save_prediction(
                _make_prediction_payload(
                    ticker=f"T{idx % 3}",
                    created_at=f"2026-12-01T10:00:{idx:02d}Z",
                )
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            ids = list(pool.map(_worker, range(24)))

        assert len(set(ids)) == 24
        assert len(store.list_predictions(limit=50)) == 24


# ── Causal News Context As-Of & Time Decay ───────────────────────────────────


def test_get_news_context_as_of_zero_leakage_and_decay(tmp_path) -> None:
    db_file = tmp_path / "news_ctx.db"
    as_of = "2026-12-10T21:00:00Z"
    articles = [
        # Exactly at as_of -> included, age = 0h, weight = 1.0
        {
            "article_id": "art_0",
            "ticker": "NVDA",
            "title": "NVDA surges on earnings beat",
            "source": "Reuters",
            "url": "https://example.com/0",
            "published_at": "2026-12-10T21:00:00Z",
            "sentiment_score": 0.8,
            "sentiment_label": "BULLISH",
            "event_tags": ["EARNINGS"],
        },
        # 48h prior -> included, age = 48h, weight = exp(-1)
        {
            "article_id": "art_48h",
            "ticker": "NVDA",
            "title": "NVDA faces minor tariff delay",
            "source": "Bloomberg",
            "url": "https://example.com/48h",
            "published_at": "2026-12-08T21:00:00Z",
            "sentiment_score": -0.4,
            "sentiment_label": "BEARISH",
            "event_tags": ["REGULATORY"],
        },
        # 1 second AFTER as_of -> MUST be excluded (zero leakage)
        {
            "article_id": "art_future",
            "ticker": "NVDA",
            "title": "NVDA crashes next day",
            "source": "FutureWire",
            "url": "https://example.com/future",
            "published_at": "2026-12-10T21:00:01Z",
            "sentiment_score": -1.0,
            "sentiment_label": "BEARISH",
            "event_tags": [],
        },
        # 7 days + 1 second BEFORE as_of -> MUST be excluded (outside 7d window)
        {
            "article_id": "art_old",
            "ticker": "NVDA",
            "title": "NVDA old story",
            "source": "Archive",
            "url": "https://example.com/old",
            "published_at": "2026-12-03T20:59:59Z",
            "sentiment_score": -1.0,
            "sentiment_label": "BEARISH",
            "event_tags": [],
        },
    ]

    with MemoryStore(db_path=db_file) as store:
        inserted = store.upsert_news_articles(articles)
        assert inserted == 4

        ctx = store.get_news_context_as_of("NVDA", as_of=as_of, window_days=7)
        assert ctx["coverage_count"] == 2
        returned_ids = {a["article_id"] for a in ctx["articles"]}
        assert returned_ids == {"art_0", "art_48h"}

        w0 = 1.0
        w48 = math.exp(-1.0)
        expected_score = (w0 * 0.8 + w48 * (-0.4)) / (w0 + w48)
        assert ctx["sentiment_score"] == pytest.approx(expected_score, abs=1e-6)
        assert ctx["sentiment_label"] == "BULLISH"

        news_df = ctx["news_df"]
        assert list(news_df.columns) == ["published_at", "sentiment_score"]
        assert len(news_df) == 2
        assert str(news_df["published_at"].dtype).startswith("datetime64")

        # Empty ticker returns neutral defaults with exact columns
        empty_ctx = store.get_news_context_as_of("UNKNOWN", as_of=as_of)
        assert empty_ctx["coverage_count"] == 0
        assert empty_ctx["sentiment_score"] == 0.0
        assert empty_ctx["sentiment_label"] == "NEUTRAL"
        assert list(empty_ctx["news_df"].columns) == ["published_at", "sentiment_score"]


# ── FinancialLexiconScorer & NewsEngine Multi-Feed Tests ─────────────────────


def test_financial_lexicon_scorer_polarity_negation_and_tags() -> None:
    scorer = FinancialLexiconScorer(backend="lexicon")

    bull = scorer.score_text("Apple beats estimates and raises guidance on strong profit growth")
    assert bull["sentiment_score"] > 0.35
    assert bull["sentiment_label"] == "BULLISH"
    assert "EARNINGS" in bull["event_tags"]

    bear = scorer.score_text("Bankruptcy lawsuit and SEC probe trigger sharp selloff")
    assert bear["sentiment_score"] < -0.4
    assert bear["sentiment_label"] == "BEARISH"
    assert "REGULATORY" in bear["event_tags"]

    negated = scorer.score_text("Company fails to beat quarterly revenue expectations")
    assert negated["sentiment_score"] < 0.0

    # Intensifier increases magnitude
    mild = scorer.score_text("Shares slightly rise")
    strong = scorer.score_text("Shares sharply surge")
    assert strong["sentiment_score"] > mild["sentiment_score"] > 0.0

    macro_crypto = scorer.score_text("Fed rate cut boosts Bitcoin ETF adoption and blockchain staking")
    assert "MACRO" in macro_crypto["event_tags"]
    assert "CRYPTO_PROTOCOL" in macro_crypto["event_tags"]

    ma = scorer.score_text("Tech giant announces $4B acquisition deal and merger")
    assert "M&A" in ma["event_tags"]


def test_news_engine_multi_source_dedup_skew_and_international_fallback(
    tmp_path, monkeypatch
) -> None:
    NewsEngine.clear_short_name_cache()
    now_utc = datetime.now(timezone.utc)
    recent_1 = (now_utc - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    recent_2 = (now_utc - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    future_ts = (now_utc + timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    epoch_recent = int((now_utc - timedelta(hours=1)).timestamp())

    requested_urls = []

    class _FakeTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym
            if sym == "7203.T":
                self.info = {"shortName": "Toyota Motor"}
                self.news = [
                    # Nested yfinance content schema
                    {
                        "id": "yf-1",
                        "content": {
                            "title": "Toyota Motor surges on strong hybrid sales",
                            "pubDate": recent_2,
                            "provider": {"displayName": "Yahoo Finance"},
                            "canonicalUrl": {"url": "https://finance.yahoo.com/news/toyota-1"},
                        },
                    },
                    # Flat legacy yfinance schema
                    {
                        "title": "Toyota announces battery partnership",
                        "publisher": "Reuters",
                        "link": "https://finance.yahoo.com/news/toyota-2",
                        "providerPublishTime": epoch_recent,
                    },
                ]
            else:
                raise RuntimeError("offline info error")

    monkeypatch.setattr(yf, "Ticker", _FakeTicker)

    google_rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
        <item>
            <title>Toyota Motor surges on strong hybrid sales - Reuters</title>
            <link>https://news.google.com/articles/dup-1</link>
            <pubDate>{recent_1}</pubDate>
            <source>Reuters</source>
        </item>
        <item>
            <title>Toyota future leaked headline</title>
            <link>https://news.google.com/articles/future-1</link>
            <pubDate>{future_ts}</pubDate>
            <source>FutureNews</source>
        </item>
        <item>
            <title>Toyota broken date headline</title>
            <link>https://news.google.com/articles/bad-date</link>
            <pubDate>not-a-valid-date</pubDate>
            <source>BadDate</source>
        </item>
        <item>
            <title>Toyota raises annual profit outlook</title>
            <link>https://news.google.com/articles/unique-g1</link>
            <pubDate>{recent_1}</pubDate>
            <source>Nikkei</source>
        </item>
    </channel></rss>""".encode("utf-8")

    def _fake_urlopen(req, timeout=5.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        requested_urls.append(url)
        if "news.google.com" in url:
            return _FakeHTTPResponse(google_rss_xml)
        # Simulate Yahoo RSS 429 rate-limit failure (must fail-soft)
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    db_file = tmp_path / "news_engine.db"
    with MemoryStore(db_path=db_file) as store:
        engine = NewsEngine(store=store)
        res = engine.fetch_and_score("7203.T", max_items=10)

        # Resolved Toyota Motor for Google News query
        assert any("Toyota+Motor+stock" in u for u in requested_urls)
        assert "yfinance" in res["sources_used"]
        assert "google_news_rss" in res["sources_used"]
        assert "yahoo_rss" not in res["sources_used"]
        assert any("yahoo_rss_http_error" in e for e in res["errors"])

        # Deduplicated duplicate headline across yfinance & Google News + dropped future/malformed dates
        titles = [a["title"] for a in res["articles"]]
        assert len(titles) == 3
        assert "Toyota future leaked headline" not in titles
        assert "Toyota broken date headline" not in titles
        assert res["coverage_count"] == 3
        assert res["sentiment_score"] > 0.2
        assert res["sentiment_label"] == "BULLISH"
        assert list(res["news_df"].columns) == ["published_at", "sentiment_score"]

        # Verify persisted in SQLite with canonical UTC ISO8601
        ctx = store.get_news_context_as_of("7203.T", as_of=now_utc + timedelta(minutes=1))
        assert ctx["coverage_count"] == 3

        # Verify offline stem fallback when yf.Ticker fails completely
        res_offline = engine.fetch_and_score("RELIANCE.NS", max_items=5)
        assert any("RELIANCE+stock" in u for u in requested_urls)
        assert isinstance(res_offline["errors"], list)


def test_news_engine_malformed_xml_and_all_sources_down(monkeypatch) -> None:
    def _bad_ticker(sym: str):
        raise ConnectionError("network disabled")

    def _bad_urlopen(req, timeout=5.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "news.google.com" in url:
            # Return HTML error page / malformed XML
            return _FakeHTTPResponse(b"<html><body>503 Service Unavailable")
        raise TimeoutError("timed out")

    monkeypatch.setattr(yf, "Ticker", _bad_ticker)
    monkeypatch.setattr(urllib.request, "urlopen", _bad_urlopen)

    engine = NewsEngine()
    res = engine.fetch_and_score("AAPL")
    assert res["coverage_count"] == 0
    assert res["articles"] == []
    assert res["sentiment_score"] == 0.0
    assert res["sentiment_label"] == "NEUTRAL"
    assert len(res["errors"]) == 3


def test_news_engine_as_of_causal_filtering_without_store(monkeypatch) -> None:
    now_utc = datetime.now(timezone.utc)
    t_early = (now_utc - timedelta(days=3)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    t_late = (now_utc - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    cutoff = now_utc - timedelta(days=1)

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
        <item>
            <title>Early bullish update</title>
            <link>https://example.com/early</link>
            <pubDate>{t_early}</pubDate>
            <description><![CDATA[<p>Strong <b>growth</b> ahead</p>]]></description>
        </item>
        <item>
            <title>Duplicate URL headline</title>
            <link>https://example.com/early</link>
            <pubDate>{t_early}</pubDate>
        </item>
        <item>
            <title>Late crash headline after cutoff</title>
            <link>https://example.com/late</link>
            <pubDate>{t_late}</pubDate>
        </item>
    </channel></rss>""".encode("utf-8")

    monkeypatch.setattr(yf, "Ticker", lambda sym: SimpleNamespace(news=[], info={}))
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=5.0: _FakeHTTPResponse(rss_xml),
    )

    engine = NewsEngine(store=None)
    res = engine.fetch_and_score("MSFT", as_of=cutoff)
    assert res["coverage_count"] == 1
    assert res["articles"][0]["title"] == "Early bullish update"
    assert res["sentiment_score"] > 0.0

    bad = engine.fetch_and_score("   ")
    assert bad["errors"] == ["invalid_ticker"]
    assert bad["coverage_count"] == 0


def test_memory_store_filters_settled_outcomes_and_error_paths(tmp_path) -> None:
    db_file = tmp_path / "extra_paths.db"
    with MemoryStore(db_path=db_file) as store:
        p1 = store.save_prediction(
            _make_prediction_payload(
                ticker="BTC-USD",
                predicted_return_pct=None,
                observed_price=100.0,
                predicted_price=110.0,
            )
        )
        p2 = store.save_prediction(
            _make_prediction_payload(
                ticker="ETH-USD",
                source="chart_image",
                contaminated=1,
            )
        )
        assert store.get_prediction(999999) is None
        assert store.mark_prediction_status(999999, "EXPIRED") is False
        assert len(store.list_predictions(ticker="BTC-USD", status=["PENDING", "SETTLED"])) == 1
        assert len(store.list_predictions(status="PENDING")) == 2

        with pytest.raises(ValueError):
            store.record_outcome(p1, "invalid_horizon", {})
        with pytest.raises(ValueError):
            store.record_outcome(999999, "signal_5bar", {
                "actual_date": "2026-12-08T21:00:00Z",
                "actual_price": 105.0,
                "actual_return_pct": 5.0,
                "abs_price_error": 5.0,
                "pct_price_error": 4.76,
                "directional_hit": 1,
                "error_category": "HIT",
            })

        store.record_outcome(
            p1,
            "signal_5bar",
            {
                "actual_date": "2026-12-08T21:00:00Z",
                "actual_price": 105.0,
                "actual_return_pct": 5.0,
                "abs_price_error": 5.0,
                "pct_price_error": 4.76,
                "directional_hit": 1,
                "error_category": "HIT",
            },
        )
        store.record_outcome(
            p2,
            "signal_5bar",
            {
                "actual_date": "2026-12-08T21:00:00Z",
                "actual_price": 90.0,
                "actual_return_pct": -10.0,
                "abs_price_error": 20.0,
                "pct_price_error": 22.2,
                "directional_hit": 0,
                "error_category": "DIRECTION_MISS",
            },
        )

        clean_settled = store.get_settled_outcomes(non_contaminated_only=True, horizon_kind="signal_5bar")
        assert len(clean_settled) == 1
        assert clean_settled[0]["ticker"] == "BTC-USD"

        all_settled = store.get_settled_outcomes(non_contaminated_only=False)
        assert len(all_settled) == 2

        # Cascade delete removes child prediction_outcomes
        store._conn.execute("DELETE FROM predictions WHERE id = ?", (p1,))
        remaining = store.get_settled_outcomes(non_contaminated_only=False)
        assert len(remaining) == 1


def test_scorer_contrast_dampener_and_finbert_fallback(monkeypatch) -> None:
    scorer = FinancialLexiconScorer(backend="lexicon")
    res = scorer.score_text("Revenue slightly rise, but guidance cut triggers drop")
    assert res["sentiment_score"] < 0.0
    assert scorer.score_text("")["sentiment_label"] == "NEUTRAL"

    # FinBERT fail-soft fallback when model loading fails
    fb_scorer = FinancialLexiconScorer(backend="finbert")
    monkeypatch.setattr(fb_scorer, "_get_finbert", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    fb_res = fb_scorer.score_text("Company beats estimates with strong profit")
    assert fb_res["sentiment_label"] == "BULLISH"


def test_news_engine_uses_archived_store_articles_when_live_feeds_empty(
    tmp_path, monkeypatch
) -> None:
    now_utc = datetime.now(timezone.utc)
    recent_archived = (now_utc - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stale_archived = (now_utc - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")

    db_file = tmp_path / "archived_fallback.db"
    with MemoryStore(db_path=db_file) as store:
        store.upsert_news_articles(
            [
                {
                    "article_id": "arch-within-7d",
                    "ticker": "AAPL",
                    "title": "Archived Apple earnings beat headline",
                    "source": "Reuters",
                    "url": "https://example.com/arch-1",
                    "published_at": recent_archived,
                    "sentiment_score": 0.72,
                    "sentiment_label": "BULLISH",
                    "event_tags": ["EARNINGS"],
                },
                {
                    "article_id": "arch-outside-7d",
                    "ticker": "AAPL",
                    "title": "Archived stale headline outside 7d window",
                    "source": "Archive",
                    "url": "https://example.com/arch-old",
                    "published_at": stale_archived,
                    "sentiment_score": -0.9,
                    "sentiment_label": "BEARISH",
                    "event_tags": [],
                },
            ]
        )

        # Live feeds return 0 items (yfinance empty + RSS errors)
        monkeypatch.setattr(yf, "Ticker", lambda sym: SimpleNamespace(news=[], info={}))
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=5.0: (_ for _ in ()).throw(TimeoutError("offline")),
        )

        engine = NewsEngine(store=store)
        res = engine.fetch_and_score("AAPL", max_items=20, as_of=None)

        assert res["coverage_count"] == 1
        assert len(res["articles"]) == 1
        assert res["articles"][0]["article_id"] == "arch-within-7d"
        assert res["sentiment_score"] == pytest.approx(0.72, abs=1e-6)
        assert res["sentiment_label"] == "BULLISH"
        assert list(res["news_df"].columns) == ["published_at", "sentiment_score"]
        assert len(res["news_df"]) == 1
        assert res["sources_used"] == []
        assert len(res["errors"]) == 2


