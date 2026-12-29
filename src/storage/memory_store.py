"""
SQLite Persistent Memory Store for StockPred
Provides thread-safe (RLock + WAL) persistence for financial news articles,
predictions (both ticker and chart_image sources), dual-horizon outcomes,
and self-learning model update logs.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

import src.config as _config

logger = logging.getLogger("MemoryStore")

_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "stockpred.db",
)
SQLITE_DB_PATH = str(getattr(_config, "SQLITE_DB_PATH", _DEFAULT_DB_PATH))

SCHEMA_VERSION = "1"
VALID_SOURCES = ("ticker", "chart_image")
VALID_STATUSES = ("PENDING", "PARTIALLY_SETTLED", "SETTLED", "EXPIRED", "ERROR")
VALID_HORIZON_KINDS = ("signal_5bar", "trajectory_14bar")
TERMINAL_STATUSES = ("SETTLED", "EXPIRED", "ERROR")


def utc_now_iso() -> str:
    """Returns the current UTC timestamp formatted as YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_utc_iso(value: Any, allow_now_if_none: bool = False) -> str:
    """
    Normalizes a datetime, date, pandas Timestamp, or ISO8601 string into
    canonical UTC ISO8601 format (``YYYY-MM-DDTHH:MM:SSZ``).
    """
    if value is None:
        if allow_now_if_none:
            return utc_now_iso()
        raise ValueError("Timestamp value cannot be None.")

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Timestamp value cannot be NaT.")
        dt = value.to_pydatetime()
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, 0, 0, 0, tzinfo=timezone.utc)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string cannot be empty.")
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            dt = datetime.fromisoformat(raw).replace(tzinfo=timezone.utc)
        else:
            iso_str = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
            dt = datetime.fromisoformat(iso_str)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


def _to_json_str(value: Any, default_obj: Any) -> str:
    if isinstance(value, str):
        # Validate JSON or wrap cleanly
        try:
            json.loads(value)
            return value
        except (json.JSONDecodeError, TypeError):
            return json.dumps(value)
    if value is None:
        return json.dumps(default_obj)
    return json.dumps(value, default=str)


class MemoryStore:
    """Thread-safe SQLite WAL persistent store for predictions, news, outcomes, and updates."""

    def __init__(self, db_path: Union[str, Path, None] = None) -> None:
        resolved = SQLITE_DB_PATH if db_path is None else str(db_path)
        self.db_path = resolved
        self._lock = threading.RLock()
        self._closed = False

        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            parent = os.path.dirname(os.path.abspath(self.db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)

        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA synchronous=NORMAL;")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS news_articles (
                    article_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT,
                    url TEXT,
                    published_at TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    sentiment_label TEXT NOT NULL,
                    event_tags_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_news_ticker_published
                    ON news_articles (ticker, published_at);

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL CHECK(source IN ('ticker', 'chart_image')),
                    ticker TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    interval TEXT NOT NULL,
                    signal_horizon_bars INTEGER NOT NULL DEFAULT 5,
                    signal_target_date TEXT NOT NULL,
                    horizon_bars INTEGER NOT NULL DEFAULT 14,
                    anchor_date TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    observed_price REAL NOT NULL,
                    predicted_price REAL NOT NULL,
                    predicted_return_pct REAL NOT NULL,
                    predicted_direction TEXT NOT NULL,
                    signal_class INTEGER NOT NULL,
                    signal_label TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    feature_schema TEXT NOT NULL,
                    predicted_trajectory_json TEXT NOT NULL,
                    news_context_json TEXT NOT NULL,
                    anomaly_context_json TEXT NOT NULL,
                    ocr_metadata_json TEXT,
                    contaminated INTEGER NOT NULL DEFAULT 0 CHECK(contaminated IN (0, 1)),
                    status TEXT NOT NULL DEFAULT 'PENDING'
                        CHECK(status IN ('PENDING', 'PARTIALLY_SETTLED', 'SETTLED', 'EXPIRED', 'ERROR'))
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_status_target
                    ON predictions (status, target_date);
                CREATE INDEX IF NOT EXISTS idx_predictions_status_signal_target
                    ON predictions (status, signal_target_date);
                CREATE INDEX IF NOT EXISTS idx_predictions_ticker_created
                    ON predictions (ticker, created_at);

                CREATE TABLE IF NOT EXISTS prediction_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
                    horizon_kind TEXT NOT NULL CHECK(horizon_kind IN ('signal_5bar', 'trajectory_14bar')),
                    settled_at TEXT NOT NULL,
                    actual_date TEXT NOT NULL,
                    actual_price REAL NOT NULL,
                    actual_return_pct REAL NOT NULL,
                    abs_price_error REAL NOT NULL,
                    pct_price_error REAL NOT NULL,
                    directional_hit INTEGER NOT NULL CHECK(directional_hit IN (0, 1)),
                    error_category TEXT NOT NULL,
                    miss_analysis_json TEXT NOT NULL,
                    UNIQUE(prediction_id, horizon_kind)
                );

                CREATE TABLE IF NOT EXISTS model_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    settled_count INTEGER NOT NULL,
                    baseline_sharpe REAL,
                    candidate_sharpe REAL,
                    baseline_bal_acc REAL,
                    candidate_bal_acc REAL,
                    baseline_rmse REAL,
                    candidate_rmse REAL,
                    rl_baseline_sharpe REAL,
                    rl_candidate_sharpe REAL,
                    promoted INTEGER NOT NULL CHECK(promoted IN (0, 1)),
                    details_json TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )

    def close(self) -> None:
        """Closes the underlying SQLite connection safely."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _row_to_prediction_dict(
        self, row: sqlite3.Row, outcomes: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        d = dict(row)
        d["predicted_trajectory"] = _safe_json_loads(d.get("predicted_trajectory_json"), [])
        d["news_context"] = _safe_json_loads(d.get("news_context_json"), {})
        d["anomaly_context"] = _safe_json_loads(d.get("anomaly_context_json"), {})
        d["ocr_metadata"] = (
            _safe_json_loads(d.get("ocr_metadata_json"), None)
            if d.get("ocr_metadata_json") is not None
            else None
        )
        if outcomes is not None:
            d["outcomes"] = outcomes
        return d

    def _fetch_outcomes_map(self, prediction_ids: Iterable[int]) -> Dict[int, Dict[str, Dict[str, Any]]]:
        ids = [int(pid) for pid in prediction_ids]
        result: Dict[int, Dict[str, Dict[str, Any]]] = {pid: {} for pid in ids}
        if not ids:
            return result
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT * FROM prediction_outcomes WHERE prediction_id IN ({placeholders}) ORDER BY id ASC",
            ids,
        ).fetchall()
        for r in rows:
            od = dict(r)
            od["miss_analysis"] = _safe_json_loads(od.get("miss_analysis_json"), {})
            result[int(od["prediction_id"])][str(od["horizon_kind"])] = od
        return result

    def save_prediction(
        self, prediction: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> int:
        """
        Persists a prediction record with canonical UTC ISO8601 timestamps.
        Accepts either a dictionary or keyword arguments (or both).
        Returns the newly inserted prediction ID.
        """
        data: Dict[str, Any] = {}
        if prediction:
            data.update(prediction)
        data.update(kwargs)

        ticker = str(data["ticker"]).strip().upper()
        if not ticker:
            raise ValueError("Prediction ticker cannot be empty.")

        source = str(data["source"]).strip()
        if source not in VALID_SOURCES:
            raise ValueError(f"Invalid prediction source '{source}'; expected one of {VALID_SOURCES}.")

        created_at = normalize_utc_iso(data.get("created_at"), allow_now_if_none=True)
        anchor_date = normalize_utc_iso(data["anchor_date"])
        signal_target_date = normalize_utc_iso(data["signal_target_date"])
        target_date = normalize_utc_iso(data["target_date"])

        currency = str(data.get("currency") or "USD").strip().upper()
        interval = str(data.get("interval") or "1d").strip().lower()
        signal_horizon_bars = int(data.get("signal_horizon_bars", 5))
        horizon_bars = int(data.get("horizon_bars", 14))

        observed_price = float(data["observed_price"])
        predicted_price = float(data["predicted_price"])
        if "predicted_return_pct" in data and data["predicted_return_pct"] is not None:
            predicted_return_pct = float(data["predicted_return_pct"])
        elif observed_price > 0:
            predicted_return_pct = ((predicted_price - observed_price) / observed_price) * 100.0
        else:
            predicted_return_pct = 0.0

        predicted_direction = str(data["predicted_direction"]).strip()
        signal_class = int(data["signal_class"])
        signal_label = str(data["signal_label"]).strip()
        confidence_score = float(data["confidence_score"])
        model_version = str(data.get("model_version") or "unknown").strip()
        feature_schema = str(data.get("feature_schema") or "v4_context").strip()

        traj_raw = (
            data["predicted_trajectory_json"]
            if "predicted_trajectory_json" in data
            else data.get("predicted_trajectory", [])
        )
        news_raw = (
            data["news_context_json"]
            if "news_context_json" in data
            else data.get("news_context", {})
        )
        anom_raw = (
            data["anomaly_context_json"]
            if "anomaly_context_json" in data
            else data.get("anomaly_context", {})
        )
        ocr_raw = (
            data["ocr_metadata_json"]
            if "ocr_metadata_json" in data
            else data.get("ocr_metadata")
        )

        predicted_trajectory_json = _to_json_str(traj_raw, [])
        news_context_json = _to_json_str(news_raw, {})
        anomaly_context_json = _to_json_str(anom_raw, {})
        ocr_metadata_json = None if ocr_raw is None else _to_json_str(ocr_raw, {})

        contaminated = 1 if bool(data.get("contaminated", 0)) else 0
        status = str(data.get("status") or "PENDING").strip().upper()
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid prediction status '{status}'; expected one of {VALID_STATUSES}.")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO predictions (
                        created_at, source, ticker, currency, interval,
                        signal_horizon_bars, signal_target_date, horizon_bars,
                        anchor_date, target_date, observed_price, predicted_price,
                        predicted_return_pct, predicted_direction, signal_class,
                        signal_label, confidence_score, model_version, feature_schema,
                        predicted_trajectory_json, news_context_json, anomaly_context_json,
                        ocr_metadata_json, contaminated, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        source,
                        ticker,
                        currency,
                        interval,
                        signal_horizon_bars,
                        signal_target_date,
                        horizon_bars,
                        anchor_date,
                        target_date,
                        observed_price,
                        predicted_price,
                        predicted_return_pct,
                        predicted_direction,
                        signal_class,
                        signal_label,
                        confidence_score,
                        model_version,
                        feature_schema,
                        predicted_trajectory_json,
                        news_context_json,
                        anomaly_context_json,
                        ocr_metadata_json,
                        contaminated,
                        status,
                    ),
                )
                row_id = int(cur.lastrowid)
                self._conn.execute("COMMIT;")
                return row_id
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_prediction(self, prediction_id: int) -> Optional[Dict[str, Any]]:
        """Fetches a single prediction record and its settled outcomes by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (int(prediction_id),),
            ).fetchone()
            if row is None:
                return None
            outcomes_map = self._fetch_outcomes_map([int(row["id"])])
            return self._row_to_prediction_dict(row, outcomes=outcomes_map.get(int(row["id"]), {}))

    def list_predictions(
        self,
        ticker: Optional[str] = None,
        status: Optional[Union[str, Iterable[str]]] = None,
        source: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Lists predictions filtered optionally by ticker, status, and source."""
        clauses: List[str] = []
        params: List[Any] = []

        if ticker:
            clauses.append("ticker = ?")
            params.append(str(ticker).strip().upper())

        if status is not None:
            if isinstance(status, str):
                clauses.append("status = ?")
                params.append(status.strip().upper())
            else:
                statuses = [str(s).strip().upper() for s in status]
                if statuses:
                    placeholders = ",".join("?" for _ in statuses)
                    clauses.append(f"status IN ({placeholders})")
                    params.extend(statuses)

        if source:
            clauses.append("source = ?")
            params.append(str(source).strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, int(limit))

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM predictions {where_sql} ORDER BY created_at DESC, id DESC LIMIT ?",
                params + [safe_limit],
            ).fetchall()
            outcomes_map = self._fetch_outcomes_map([int(r["id"]) for r in rows])
            return [
                self._row_to_prediction_dict(r, outcomes=outcomes_map.get(int(r["id"]), {}))
                for r in rows
            ]

    def get_due_predictions(self, as_of: Optional[Any] = None) -> List[Dict[str, Any]]:
        """
        Returns predictions needing ``signal_5bar`` or ``trajectory_14bar`` settlement
        as of ``as_of`` (defaulting to current UTC), excluding ``'SETTLED'``,
        ``'EXPIRED'``, and ``'ERROR'``.
        """
        as_of_iso = normalize_utc_iso(as_of, allow_now_if_none=True)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*
                FROM predictions p
                WHERE p.status NOT IN ('SETTLED', 'EXPIRED', 'ERROR')
                  AND (
                    (
                        p.signal_target_date <= ?
                        AND NOT EXISTS (
                            SELECT 1 FROM prediction_outcomes o
                            WHERE o.prediction_id = p.id AND o.horizon_kind = 'signal_5bar'
                        )
                    )
                    OR (
                        p.target_date <= ?
                        AND NOT EXISTS (
                            SELECT 1 FROM prediction_outcomes o
                            WHERE o.prediction_id = p.id AND o.horizon_kind = 'trajectory_14bar'
                        )
                    )
                  )
                ORDER BY p.anchor_date ASC, p.id ASC
                """,
                (as_of_iso, as_of_iso),
            ).fetchall()

            outcomes_map = self._fetch_outcomes_map([int(r["id"]) for r in rows])
            results: List[Dict[str, Any]] = []
            for row in rows:
                pid = int(row["id"])
                settled = outcomes_map.get(pid, {})
                due_horizons: List[str] = []
                if row["signal_target_date"] <= as_of_iso and "signal_5bar" not in settled:
                    due_horizons.append("signal_5bar")
                if row["target_date"] <= as_of_iso and "trajectory_14bar" not in settled:
                    due_horizons.append("trajectory_14bar")

                item = self._row_to_prediction_dict(row, outcomes=settled)
                item["due_horizons"] = due_horizons
                results.append(item)
            return results

    def record_outcome(
        self,
        prediction_id: int,
        horizon_kind: str,
        outcome_dict: Dict[str, Any],
        new_status: Optional[str] = None,
    ) -> bool:
        """
        Idempotently records a settlement outcome inside an atomic ``BEGIN IMMEDIATE``
        transaction using ``ON CONFLICT(prediction_id, horizon_kind) DO NOTHING``.
        Returns ``True`` if a new outcome row was inserted, ``False`` if it already existed.
        """
        if horizon_kind not in VALID_HORIZON_KINDS:
            raise ValueError(
                f"Invalid horizon_kind '{horizon_kind}'; expected one of {VALID_HORIZON_KINDS}."
            )
        if new_status is not None and new_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid new_status '{new_status}'; expected one of {VALID_STATUSES}."
            )

        settled_at = normalize_utc_iso(outcome_dict.get("settled_at"), allow_now_if_none=True)
        actual_date = normalize_utc_iso(outcome_dict["actual_date"])
        actual_price = float(outcome_dict["actual_price"])
        actual_return_pct = float(outcome_dict["actual_return_pct"])
        abs_price_error = float(outcome_dict["abs_price_error"])
        pct_price_error = float(outcome_dict["pct_price_error"])
        directional_hit = 1 if bool(outcome_dict["directional_hit"]) else 0
        error_category = str(outcome_dict["error_category"]).strip()
        miss_raw = (
            outcome_dict["miss_analysis_json"]
            if "miss_analysis_json" in outcome_dict
            else outcome_dict.get("miss_analysis", {})
        )
        miss_analysis_json = _to_json_str(miss_raw, {})

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                pred_row = self._conn.execute(
                    "SELECT id, status FROM predictions WHERE id = ?",
                    (int(prediction_id),),
                ).fetchone()
                if pred_row is None:
                    raise ValueError(f"Prediction id={prediction_id} does not exist.")

                cur = self._conn.execute(
                    """
                    INSERT INTO prediction_outcomes (
                        prediction_id, horizon_kind, settled_at, actual_date,
                        actual_price, actual_return_pct, abs_price_error,
                        pct_price_error, directional_hit, error_category,
                        miss_analysis_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(prediction_id, horizon_kind) DO NOTHING
                    """,
                    (
                        int(prediction_id),
                        horizon_kind,
                        settled_at,
                        actual_date,
                        actual_price,
                        actual_return_pct,
                        abs_price_error,
                        pct_price_error,
                        directional_hit,
                        error_category,
                        miss_analysis_json,
                    ),
                )
                inserted = cur.rowcount > 0

                if new_status is not None:
                    self._conn.execute(
                        "UPDATE predictions SET status = ? WHERE id = ?",
                        (new_status, int(prediction_id)),
                    )
                elif inserted and pred_row["status"] not in TERMINAL_STATUSES:
                    settled_kinds = {
                        r["horizon_kind"]
                        for r in self._conn.execute(
                            "SELECT horizon_kind FROM prediction_outcomes WHERE prediction_id = ?",
                            (int(prediction_id),),
                        ).fetchall()
                    }
                    inferred_status = (
                        "SETTLED" if "trajectory_14bar" in settled_kinds else "PARTIALLY_SETTLED"
                    )
                    self._conn.execute(
                        "UPDATE predictions SET status = ? WHERE id = ?",
                        (inferred_status, int(prediction_id)),
                    )

                self._conn.execute("COMMIT;")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def mark_prediction_status(
        self, prediction_id: int, status: str, note: Optional[str] = None
    ) -> bool:
        """Updates a prediction's status and optionally records a status note in anomaly_context_json."""
        norm_status = str(status).strip().upper()
        if norm_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{norm_status}'; expected one of {VALID_STATUSES}."
            )

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT id, anomaly_context_json FROM predictions WHERE id = ?",
                    (int(prediction_id),),
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return False

                if note is not None:
                    ctx = _safe_json_loads(row["anomaly_context_json"], {})
                    if not isinstance(ctx, dict):
                        ctx = {"raw_context": ctx}
                    ctx["status_note"] = str(note)
                    ctx["status_updated_at"] = utc_now_iso()
                    self._conn.execute(
                        "UPDATE predictions SET status = ?, anomaly_context_json = ? WHERE id = ?",
                        (norm_status, json.dumps(ctx, default=str), int(prediction_id)),
                    )
                else:
                    self._conn.execute(
                        "UPDATE predictions SET status = ? WHERE id = ?",
                        (norm_status, int(prediction_id)),
                    )
                self._conn.execute("COMMIT;")
                return True
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def upsert_news_articles(self, articles: List[Dict[str, Any]]) -> int:
        """Upserts scored financial news articles into ``news_articles``. Returns row count."""
        if not articles:
            return 0

        now_iso = utc_now_iso()
        rows_to_upsert: List[tuple] = []
        for art in articles:
            ticker = str(art["ticker"]).strip().upper()
            title = str(art["title"]).strip()
            if not ticker or not title:
                continue
            article_id = str(art["article_id"]).strip()
            source = str(art.get("source") or "").strip() or None
            url = str(art.get("url") or "").strip() or None
            published_at = normalize_utc_iso(art["published_at"])
            fetched_at = normalize_utc_iso(art.get("fetched_at") or now_iso)
            sentiment_score = max(-1.0, min(1.0, float(art["sentiment_score"])))
            sentiment_label = str(art["sentiment_label"]).strip().upper()
            tags_raw = (
                art["event_tags_json"]
                if "event_tags_json" in art
                else art.get("event_tags", [])
            )
            event_tags_json = _to_json_str(tags_raw, [])
            rows_to_upsert.append(
                (
                    article_id,
                    ticker,
                    title,
                    source,
                    url,
                    published_at,
                    fetched_at,
                    sentiment_score,
                    sentiment_label,
                    event_tags_json,
                )
            )

        if not rows_to_upsert:
            return 0

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.executemany(
                    """
                    INSERT INTO news_articles (
                        article_id, ticker, title, source, url,
                        published_at, fetched_at, sentiment_score,
                        sentiment_label, event_tags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(article_id) DO UPDATE SET
                        ticker = excluded.ticker,
                        title = excluded.title,
                        source = excluded.source,
                        url = excluded.url,
                        published_at = excluded.published_at,
                        fetched_at = excluded.fetched_at,
                        sentiment_score = excluded.sentiment_score,
                        sentiment_label = excluded.sentiment_label,
                        event_tags_json = excluded.event_tags_json
                    """,
                    rows_to_upsert,
                )
                self._conn.execute("COMMIT;")
                return len(rows_to_upsert)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_news_context_as_of(
        self, ticker: str, as_of: Any, window_days: int = 7
    ) -> Dict[str, Any]:
        """
        Retrieves strictly causal news context for ``ticker`` with
        ``as_of - window_days <= published_at <= as_of``, computing exponential
        time-decay sentiment (half-life tau = 48 hours) and returning a DataFrame
        with exact columns ``["published_at", "sentiment_score"]``.
        """
        clean_ticker = str(ticker).strip().upper()
        as_of_iso = normalize_utc_iso(as_of, allow_now_if_none=True)
        as_of_dt = datetime.fromisoformat(as_of_iso.replace("Z", "+00:00"))
        window_start_dt = as_of_dt - timedelta(days=max(0, int(window_days)))
        window_start_iso = window_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM news_articles
                WHERE ticker = ?
                  AND published_at >= ?
                  AND published_at <= ?
                ORDER BY published_at DESC, article_id ASC
                """,
                (clean_ticker, window_start_iso, as_of_iso),
            ).fetchall()

        articles: List[Dict[str, Any]] = []
        weighted_sum = 0.0
        weight_total = 0.0

        for row in rows:
            art = dict(row)
            art["event_tags"] = _safe_json_loads(art.get("event_tags_json"), [])
            pub_dt = datetime.fromisoformat(art["published_at"].replace("Z", "+00:00"))
            age_hours = max(0.0, (as_of_dt - pub_dt).total_seconds() / 3600.0)
            decay_weight = math.exp(-age_hours / 48.0)
            art["decay_weight"] = decay_weight
            articles.append(art)

            weighted_sum += decay_weight * float(art["sentiment_score"])
            weight_total += decay_weight

        if weight_total > 0.0:
            sentiment_score = max(-1.0, min(1.0, weighted_sum / weight_total))
        else:
            sentiment_score = 0.0

        if sentiment_score >= 0.15:
            sentiment_label = "BULLISH"
        elif sentiment_score <= -0.15:
            sentiment_label = "BEARISH"
        else:
            sentiment_label = "NEUTRAL"

        if articles:
            news_df = pd.DataFrame(
                {
                    "published_at": pd.to_datetime(
                        [a["published_at"] for a in articles], utc=True
                    ),
                    "sentiment_score": [float(a["sentiment_score"]) for a in articles],
                }
            )
        else:
            news_df = pd.DataFrame(
                {
                    "published_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "sentiment_score": pd.Series(dtype="float64"),
                }
            )

        return {
            "articles": articles,
            "news_df": news_df,
            "sentiment_score": float(sentiment_score),
            "sentiment_label": sentiment_label,
            "coverage_count": len(articles),
        }

    def get_settled_outcomes(
        self,
        non_contaminated_only: bool = True,
        horizon_kind: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Fetches joined prediction + outcome rows for self-learning & diagnostics."""
        clauses: List[str] = []
        params: List[Any] = []
        if non_contaminated_only:
            clauses.append("p.contaminated = 0")
        if horizon_kind is not None:
            clauses.append("o.horizon_kind = ?")
            params.append(str(horizon_kind))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    o.*,
                    p.ticker AS ticker,
                    p.source AS source,
                    p.currency AS currency,
                    p.interval AS interval,
                    p.anchor_date AS anchor_date,
                    p.signal_target_date AS signal_target_date,
                    p.target_date AS target_date,
                    p.observed_price AS observed_price,
                    p.predicted_price AS predicted_price,
                    p.predicted_return_pct AS predicted_return_pct,
                    p.predicted_direction AS predicted_direction,
                    p.signal_class AS signal_class,
                    p.signal_label AS signal_label,
                    p.confidence_score AS confidence_score,
                    p.contaminated AS contaminated,
                    p.status AS prediction_status
                FROM prediction_outcomes o
                JOIN predictions p ON p.id = o.prediction_id
                {where_sql}
                ORDER BY o.settled_at DESC, o.id DESC
                LIMIT ?
                """,
                params + [max(1, int(limit))],
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["miss_analysis"] = _safe_json_loads(item.get("miss_analysis_json"), {})
            results.append(item)
        return results

    def log_model_update(
        self, update_data: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> int:
        """Logs a gated self-learning model update evaluation and promotion decision."""
        data: Dict[str, Any] = {}
        if update_data:
            data.update(update_data)
        data.update(kwargs)

        created_at = normalize_utc_iso(data.get("created_at"), allow_now_if_none=True)
        trigger_reason = str(data.get("trigger_reason") or "manual").strip()
        settled_count = int(data.get("settled_count", 0))
        promoted = 1 if bool(data.get("promoted", 0)) else 0
        details_raw = (
            data["details_json"] if "details_json" in data else data.get("details", {})
        )
        details_json = _to_json_str(details_raw, {})

        def _opt_float(key: str) -> Optional[float]:
            val = data.get(key)
            return None if val is None else float(val)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO model_updates (
                        created_at, trigger_reason, settled_count,
                        baseline_sharpe, candidate_sharpe,
                        baseline_bal_acc, candidate_bal_acc,
                        baseline_rmse, candidate_rmse,
                        rl_baseline_sharpe, rl_candidate_sharpe,
                        promoted, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        trigger_reason,
                        settled_count,
                        _opt_float("baseline_sharpe"),
                        _opt_float("candidate_sharpe"),
                        _opt_float("baseline_bal_acc"),
                        _opt_float("candidate_bal_acc"),
                        _opt_float("baseline_rmse"),
                        _opt_float("candidate_rmse"),
                        _opt_float("rl_baseline_sharpe"),
                        _opt_float("rl_candidate_sharpe"),
                        promoted,
                        details_json,
                    ),
                )
                row_id = int(cur.lastrowid)
                self._conn.execute("COMMIT;")
                return row_id
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_learning_summary(self, recent_updates_limit: int = 10) -> Dict[str, Any]:
        """
        Returns aggregated statistics across predictions, settled outcomes,
        error categories, and recent gated model updates.
        """
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS total, COALESCE(SUM(contaminated), 0) AS contaminated FROM predictions"
            ).fetchone()
            total_predictions = int(total_row["total"]) if total_row else 0
            contaminated_count = int(total_row["contaminated"]) if total_row else 0

            counts_by_status: Dict[str, int] = {s: 0 for s in VALID_STATUSES}
            for r in self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM predictions GROUP BY status"
            ).fetchall():
                counts_by_status[str(r["status"])] = int(r["cnt"])

            counts_by_source: Dict[str, int] = {s: 0 for s in VALID_SOURCES}
            for r in self._conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM predictions GROUP BY source"
            ).fetchall():
                counts_by_source[str(r["source"])] = int(r["cnt"])

            agg_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS cnt,
                    AVG(directional_hit) AS hit_rate,
                    AVG(abs_price_error) AS mean_abs_err,
                    AVG(pct_price_error) AS mean_pct_err
                FROM prediction_outcomes
                """
            ).fetchone()
            settled_outcomes_count = int(agg_row["cnt"]) if agg_row else 0
            directional_hit_rate = (
                float(agg_row["hit_rate"])
                if agg_row and agg_row["hit_rate"] is not None
                else 0.0
            )
            mean_abs_error = (
                float(agg_row["mean_abs_err"])
                if agg_row and agg_row["mean_abs_err"] is not None
                else 0.0
            )
            mean_pct_error = (
                float(agg_row["mean_pct_err"])
                if agg_row and agg_row["mean_pct_err"] is not None
                else 0.0
            )

            outcomes_by_horizon: Dict[str, Dict[str, Any]] = {
                hk: {
                    "count": 0,
                    "directional_hit_rate": 0.0,
                    "directional_hit_rate_pct": 0.0,
                    "mean_abs_price_error": 0.0,
                    "mean_pct_price_error": 0.0,
                }
                for hk in VALID_HORIZON_KINDS
            }
            for r in self._conn.execute(
                """
                SELECT
                    horizon_kind,
                    COUNT(*) AS cnt,
                    AVG(directional_hit) AS hit_rate,
                    AVG(abs_price_error) AS mean_abs_err,
                    AVG(pct_price_error) AS mean_pct_err
                FROM prediction_outcomes
                GROUP BY horizon_kind
                """
            ).fetchall():
                hk = str(r["horizon_kind"])
                hr = float(r["hit_rate"] or 0.0)
                outcomes_by_horizon[hk] = {
                    "count": int(r["cnt"]),
                    "directional_hit_rate": hr,
                    "directional_hit_rate_pct": hr * 100.0,
                    "mean_abs_price_error": float(r["mean_abs_err"] or 0.0),
                    "mean_pct_price_error": float(r["mean_pct_err"] or 0.0),
                }

            error_category_breakdown: Dict[str, int] = {}
            for r in self._conn.execute(
                "SELECT error_category, COUNT(*) AS cnt FROM prediction_outcomes GROUP BY error_category"
            ).fetchall():
                error_category_breakdown[str(r["error_category"])] = int(r["cnt"])

            update_rows = self._conn.execute(
                "SELECT * FROM model_updates ORDER BY created_at DESC, id DESC LIMIT ?",
                (max(1, int(recent_updates_limit)),),
            ).fetchall()
            recent_model_updates: List[Dict[str, Any]] = []
            for r in update_rows:
                ud = dict(r)
                ud["details"] = _safe_json_loads(ud.get("details_json"), {})
                recent_model_updates.append(ud)

        return {
            "schema_version": SCHEMA_VERSION,
            "total_predictions": total_predictions,
            "contaminated_count": contaminated_count,
            "counts_by_status": counts_by_status,
            "counts_by_source": counts_by_source,
            "settled_outcomes_count": settled_outcomes_count,
            "directional_hit_rate": directional_hit_rate,
            "directional_hit_rate_pct": directional_hit_rate * 100.0,
            "mean_abs_error": mean_abs_error,
            "mean_pct_error": mean_pct_error,
            "outcomes_by_horizon": outcomes_by_horizon,
            "error_category_breakdown": error_category_breakdown,
            "recent_model_updates": recent_model_updates,
        }
