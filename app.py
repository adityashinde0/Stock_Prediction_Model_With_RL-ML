# -*- coding: utf-8 -*-
"""
Stock Vision Predictor - Main Web Application
Gradio Interface combining lazy OCR chart reading, live market data ingestion,
signal classification, 14-step trajectory forecasting, ensemble consensus checks,
and honest out-of-sample backtesting with equity curve visualization.
"""

import html
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

try:
    import spaces
except ImportError:
    class spaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def decorator(func):
                return func

            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return decorator

from src.backtester.metrics import StrategyBacktester
from src.config import (
    ASSETS_DIR,
    DEFAULT_TICKER,
    DEFAULT_TIMEFRAME,
    FALLBACK_TICKERS,
    FEATURE_SCHEMA_VERSION,
    INTRADAY_MAX_PERIOD,
    MODELS_DIR,
    SAMPLE_CHARTS_DIR,
    SQLITE_DB_PATH,
    SUPPORTED_TIMEFRAMES,
    get_exchange_close_cutoff_utc,
    get_full_history_period,
    get_recommended_period,
)
from src.data.anomaly_detector import (
    SHOCK_FEATURE_COLS,
    summarize_historical_shocks,
)
from src.data.fetcher import MarketDataFetcher
from src.data.indicators import TechnicalIndicatorEngine
from src.data.news_engine import NewsEngine
from src.models.consensus import (
    apply_news_sentiment_adjustment,
    evaluate_consensus,
)
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.self_learning import PredictionEvaluator, SelfLearningPipeline
from src.models.signal_classifier import SignalClassifier
from src.storage.memory_store import MemoryStore, utc_now_iso
from src.ui.charts import (
    _empty_chart_figure,
    _format_price as _charts_format_price,
    calculate_risk_metrics,
    create_equity_curve_chart,
    create_plotly_forecast_chart,
    format_risk_card,
)
from src.ui.icons import consensus_badge_html, svg_icon
from src.ui.theme import (
    CUSTOM_HEAD,
    build_footer_html,
    build_gradio_theme,
    build_topbar_and_hero_html,
    build_wave_backdrop_html,
    create_awaiting_forecast_figure,
)
from src.vision.ocr_engine import ChartOCREngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AppOrchestrator")

# Lightweight instances created at startup; EasyOCR weights load lazily on first image upload
_ocr_engine: Optional[ChartOCREngine] = None
_ocr_lock = threading.Lock()
_model_lock = threading.Lock()
classifier = SignalClassifier(feature_schema=FEATURE_SCHEMA_VERSION)
forecaster = PriceTrajectoryForecaster(
    forecast_horizon=14,
    feature_schema=FEATURE_SCHEMA_VERSION,
)
backtester = StrategyBacktester()


def get_ocr_engine() -> ChartOCREngine:
    """Lazy-initializes EasyOCR only when an uploaded chart image actually requires OCR."""
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                _ocr_engine = ChartOCREngine(gpu=True, auto_init=True)
    return _ocr_engine


def _load_custom_css() -> str:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        return css_path.read_text(encoding="utf-8")
    return ""


def _load_training_summary() -> Optional[dict]:
    metrics_path = MODELS_DIR / "training_metrics.json"
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None


CUSTOM_CSS = _load_custom_css()


def _format_banner(kind: str, message: str) -> str:
    css_class = {
        "ok": "sanity-banner-ok",
        "warn": "sanity-banner-warn",
        "info": "sanity-banner-info",
    }.get(kind, "sanity-banner-info")
    return f'<div class="{css_class}">{message}</div>'


def _banner_item(icon_name: str, tone: str, content: str) -> str:
    return f'<span class="sv-banner-item">{svg_icon(icon_name, tone=tone, size=15)}{content}</span>'


def _format_price(price: float, currency: str = "USD") -> str:
    return _charts_format_price(price, currency=currency)


def _bar_close_utc_iso(ts: Any, ticker: str, interval: str) -> str:
    """Converts a bar timestamp to canonical UTC ISO8601 aligned to exchange close."""
    clean_interval = str(interval or "1d").strip().lower()
    t = pd.Timestamp(ts)
    if clean_interval in INTRADAY_MAX_PERIOD:
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")
    cutoff_hms = get_exchange_close_cutoff_utc(ticker)
    naive = t.tz_localize(None) if t.tzinfo is not None else t
    return f"{naive.strftime('%Y-%m-%d')}T{cutoff_hms}Z"


def _compute_target_dates_utc(
    processed_df: pd.DataFrame,
    trajectory_res: Dict[str, Any],
    ticker: str,
    interval: str,
) -> Tuple[str, str, str]:
    """Returns (anchor_date, signal_target_date, target_date) in canonical UTC ISO8601."""
    if isinstance(processed_df.index, pd.DatetimeIndex) and len(processed_df.index) > 0:
        anchor_ts = pd.Timestamp(processed_df.index[-1])
    else:
        anchor_ts = pd.Timestamp.now(tz="UTC")
    anchor_iso = _bar_close_utc_iso(anchor_ts, ticker=ticker, interval=interval)

    forecast_dates = list(trajectory_res.get("forecast_dates") or [])
    if len(forecast_dates) >= 5:
        sig_ts = pd.Timestamp(forecast_dates[4])
    elif forecast_dates:
        sig_ts = pd.Timestamp(forecast_dates[-1])
    else:
        sig_ts = anchor_ts + pd.Timedelta(days=5)

    if forecast_dates:
        traj_ts = pd.Timestamp(forecast_dates[-1])
    else:
        traj_ts = anchor_ts + pd.Timedelta(days=14)

    sig_iso = _bar_close_utc_iso(sig_ts, ticker=ticker, interval=interval)
    traj_iso = _bar_close_utc_iso(traj_ts, ticker=ticker, interval=interval)
    return anchor_iso, sig_iso, traj_iso


def _extract_latest_shock_stats(processed_df: pd.DataFrame) -> Dict[str, float]:
    """Extracts latest causal shock feature values from processed_df safely."""
    stats: Dict[str, float] = {}
    if processed_df is None or processed_df.empty:
        return stats
    last_row = processed_df.iloc[-1]
    for col in SHOCK_FEATURE_COLS:
        if col in processed_df.columns:
            try:
                val = float(last_row[col])
                stats[col] = round(val, 4) if np.isfinite(val) else 0.0
            except (TypeError, ValueError):
                stats[col] = 0.0
    return stats


def _safe_http_url(raw_url: Any) -> str:
    """Allows only http:// or https:// URLs for rendered anchor tags."""
    url = str(raw_url or "").strip()
    lower = url.lower()
    if lower.startswith("https://") or lower.startswith("http://"):
        return url
    return ""


def _render_news_shock_html(
    ticker: str,
    news_enabled: bool,
    news_ctx: Optional[Dict[str, Any]],
    news_adj: Optional[Dict[str, Any]],
    historical_shocks: List[Dict[str, Any]],
    latest_shock: Optional[Dict[str, float]] = None,
    empty_note: Optional[str] = None,
) -> str:
    """Renders the HTML-escaped News & Historical Event Context panel."""
    if empty_note:
        return (
            '<div class="sv-news-shock-card">'
            f'<div class="sv-ns-header"><h3>{svg_icon("info", tone="info", size=17)}News &amp; Historical Event Context</h3></div>'
            f'<p class="sv-ns-muted">{html.escape(empty_note)}</p>'
            "</div>"
        )

    safe_ticker = html.escape(str(ticker))
    ctx = news_ctx or {}
    adj = news_adj or {}
    articles = list(ctx.get("articles") or [])
    score = float(ctx.get("sentiment_score", 0.0) or 0.0)
    label = str(ctx.get("sentiment_label") or "NEUTRAL").upper()
    coverage = int(ctx.get("coverage_count", len(articles)) or 0)
    sources_used = [str(s) for s in (ctx.get("sources_used") or []) if s]

    pill_cls = (
        "sv-sent-bull" if label == "BULLISH"
        else "sv-sent-bear" if label == "BEARISH"
        else "sv-sent-neut"
    )

    if not news_enabled:
        sent_summary = '<span class="sv-sent-pill sv-sent-neut">NEWS DISABLED</span>'
        adj_note = "Free news ingestion was disabled for this run."
    else:
        safe_sources = html.escape(", ".join(sources_used)) if sources_used else "none (offline / empty)"
        sent_summary = (
            f'<span class="sv-sent-pill {pill_cls}">{html.escape(label)} ({score:+.2f})</span> '
            f'<span class="sv-ns-meta">Coverage: <b>{coverage}</b> headline(s) · Feeds: <code>{safe_sources}</code></span>'
        )
        if adj.get("applied"):
            adj_note = (
                f"Bounded news adjustment applied: "
                f"<b>{float(adj.get('prob_shift_pct', 0.0)):+.2f}%</b> class probability shift, "
                f"<b>{float(adj.get('drift_shift_pct', 0.0)):+.2f}%</b> 14-bar drift modifier."
            )
        else:
            adj_note = "No post-model news shift applied (neutral sentiment or zero recent coverage)."

    if not news_enabled:
        news_items_html = '<p class="sv-ns-muted">Enable <b>Include Free Financial News</b> to fetch and score live headlines.</p>'
    elif not articles:
        news_items_html = '<p class="sv-ns-muted">No recent headlines retrieved (offline or no feed items within window).</p>'
    else:
        rows_html: List[str] = []
        for art in articles[:8]:
            title_safe = html.escape(str(art.get("title") or "Untitled"))
            source_safe = html.escape(str(art.get("source") or "Unknown"))
            pub_safe = html.escape(str(art.get("published_at") or "")[:16].replace("T", " "))
            a_score = float(art.get("sentiment_score", 0.0) or 0.0)
            a_lbl = str(art.get("sentiment_label") or "NEUTRAL").upper()
            a_cls = (
                "sv-sent-bull" if a_lbl == "BULLISH"
                else "sv-sent-bear" if a_lbl == "BEARISH"
                else "sv-sent-neut"
            )
            tags = [html.escape(str(t)) for t in (art.get("event_tags") or []) if t]
            tags_html = "".join(f'<span class="sv-tag-chip">{t}</span>' for t in tags[:3])
            safe_url = _safe_http_url(art.get("url"))
            title_node = (
                f'<a href="{html.escape(safe_url, quote=True)}" target="_blank" rel="noopener noreferrer">{title_safe}</a>'
                if safe_url
                else title_safe
            )
            rows_html.append(
                '<li class="sv-news-item">'
                f'<div class="sv-news-title">{title_node}</div>'
                f'<div class="sv-news-meta">'
                f'<span class="sv-sent-pill {a_cls}">{html.escape(a_lbl)} {a_score:+.2f}</span>'
                f'<span>{source_safe}</span>'
                f'<span>{pub_safe} UTC</span>'
                f'{tags_html}'
                "</div>"
                "</li>"
            )
        news_items_html = f'<ul class="sv-news-list">{"".join(rows_html)}</ul>'

    latest_s = latest_shock or {}
    latest_shock_html = (
        '<div class="sv-shock-latest">'
        f'<span>Latest Bar Shock: <code>{float(latest_s.get("Event_Shock_Score", 0.0)):+.2f}</code></span> · '
        f'<span>Ret Z20: <code>{float(latest_s.get("Return_ZScore_20", 0.0)):+.2f}</code></span> · '
        f'<span>Vol Z20: <code>{float(latest_s.get("Volume_Shock_ZScore_20", 0.0)):+.2f}</code></span> · '
        f'<span>Gap: <code>{float(latest_s.get("Gap_Shock", 0.0)) * 100.0:+.2f}%</code></span>'
        "</div>"
    )

    if not historical_shocks:
        shocks_html = '<p class="sv-ns-muted">No extreme historical price/volume shock bars detected in loaded window.</p>'
    else:
        shock_rows: List[str] = []
        for ev in historical_shocks[:5]:
            s_date = html.escape(str(ev.get("date") or ""))
            s_tag = html.escape(str(ev.get("driver_tag") or "VOLATILITY_SPIKE"))
            ret_pct = float(ev.get("return_pct", 0.0) or 0.0)
            gap_pct = float(ev.get("gap_pct", 0.0) or 0.0)
            vol_z = float(ev.get("volume_zscore", 0.0) or 0.0)
            s_score = float(ev.get("shock_score", 0.0) or 0.0)
            tone_cls = "sv-sent-bull" if ret_pct >= 0 else "sv-sent-bear"
            shock_rows.append(
                "<tr>"
                f"<td><code>{s_date}</code></td>"
                f'<td><span class="sv-tag-chip">{s_tag}</span></td>'
                f'<td><span class="sv-sent-pill {tone_cls}">{ret_pct:+.2f}%</span></td>'
                f"<td><code>{gap_pct:+.2f}%</code></td>"
                f"<td><code>{vol_z:+.2f}</code></td>"
                f"<td><code>{s_score:+.2f}</code></td>"
                "</tr>"
            )
        shocks_html = (
            '<table class="sv-shock-table">'
            "<thead><tr><th>Date</th><th>Driver</th><th>Return</th><th>Gap</th><th>Vol Z20</th><th>Shock</th></tr></thead>"
            f"<tbody>{''.join(shock_rows)}</tbody>"
            "</table>"
        )

    return (
        '<div class="sv-news-shock-card">'
        f'<div class="sv-ns-header"><h3>{svg_icon("activity", tone="pine", size=17)}News &amp; Historical Event Context · <code>{safe_ticker}</code></h3></div>'
        '<div class="sv-ns-grid">'
        '<div class="sv-ns-col">'
        '<div class="sv-ns-subtitle">FREE FINANCIAL NEWS &amp; SENTIMENT</div>'
        f'<div class="sv-ns-status-line">{sent_summary}</div>'
        f'<p class="sv-ns-adj">{adj_note}</p>'
        f"{news_items_html}"
        "</div>"
        '<div class="sv-ns-col">'
        '<div class="sv-ns-subtitle">PRE-ARCHIVE HISTORICAL SHOCK DRIVERS</div>'
        f"{latest_shock_html}"
        f"{shocks_html}"
        "</div>"
        "</div>"
        "</div>"
    )


def _render_memory_summary_html(summary: Optional[Dict[str, Any]]) -> str:
    """Renders HTML-escaped Prediction Memory & Self-Learning metrics and update log."""
    if not summary or summary.get("total_predictions", 0) == 0 and not summary.get("recent_model_updates"):
        return (
            '<div class="sv-memory-card">'
            f'<h3>{svg_icon("repeat", tone="pine", size=17)}Prediction Memory &amp; Self-Learning Overview</h3>'
            '<p class="sv-ns-muted">No predictions persisted yet. Run an analysis with <b>Save to Prediction Memory</b> enabled to begin tracking live outcomes.</p>'
            "</div>"
        )

    by_status = summary.get("counts_by_status") or {}
    by_source = summary.get("counts_by_source") or {}
    by_horizon = summary.get("outcomes_by_horizon") or {}
    h5 = by_horizon.get("signal_5bar") or {}
    h14 = by_horizon.get("trajectory_14bar") or {}
    err_cats = summary.get("error_category_breakdown") or {}
    updates = list(summary.get("recent_model_updates") or [])

    total_pred = int(summary.get("total_predictions", 0))
    settled_cnt = int(by_status.get("SETTLED", 0))
    partial_cnt = int(by_status.get("PARTIALLY_SETTLED", 0))
    pending_cnt = int(by_status.get("PENDING", 0))
    other_cnt = int(by_status.get("EXPIRED", 0)) + int(by_status.get("ERROR", 0))
    contam_cnt = int(summary.get("contaminated_count", 0))

    h5_rate = float(h5.get("directional_hit_rate_pct", 0.0) or 0.0)
    h5_n = int(h5.get("count", 0) or 0)
    h14_rate = float(h14.get("directional_hit_rate_pct", 0.0) or 0.0)
    h14_n = int(h14.get("count", 0) or 0)
    overall_hr = float(summary.get("directional_hit_rate_pct", 0.0) or 0.0)
    mean_pct_err = float(summary.get("mean_pct_error", 0.0) or 0.0)

    cat_chips = (
        " ".join(
            f'<span class="sv-tag-chip">{html.escape(str(k))}: {int(v)}</span>'
            for k, v in sorted(err_cats.items())
        )
        if err_cats
        else '<span class="sv-ns-muted">No settled outcomes yet.</span>'
    )

    if updates:
        upd_rows: List[str] = []
        for u in updates[:8]:
            created = html.escape(str(u.get("created_at") or "")[:19].replace("T", " "))
            reason = html.escape(str(u.get("trigger_reason") or "manual"))
            scount = int(u.get("settled_count", 0))
            b_sh = u.get("baseline_sharpe")
            c_sh = u.get("candidate_sharpe")
            b_rmse = u.get("baseline_rmse")
            c_rmse = u.get("candidate_rmse")
            promoted_flag = bool(u.get("promoted", 0))
            badge_cls = "sv-sent-bull" if promoted_flag else "sv-sent-neut"
            badge_txt = "PROMOTED" if promoted_flag else "REJECTED"
            sh_txt = f"{b_sh:.2f} → {c_sh:.2f}" if (b_sh is not None and c_sh is not None) else (f"N/A → {c_sh:.2f}" if c_sh is not None else "N/A")
            rmse_txt = f"{b_rmse:.4f} → {c_rmse:.4f}" if (b_rmse is not None and c_rmse is not None) else (f"N/A → {c_rmse:.4f}" if c_rmse is not None else "N/A")
            upd_rows.append(
                "<tr>"
                f"<td><code>{created}</code></td>"
                f"<td>{reason}</td>"
                f"<td>{scount}</td>"
                f"<td><code>{html.escape(sh_txt)}</code></td>"
                f"<td><code>{html.escape(rmse_txt)}</code></td>"
                f'<td><span class="sv-sent-pill {badge_cls}">{badge_txt}</span></td>'
                "</tr>"
            )
        updates_html = (
            '<div class="sv-ns-subtitle" style="margin-top:14px;">RECENT SELF-LEARNING GATE LOGS</div>'
            '<table class="sv-shock-table">'
            "<thead><tr><th>Timestamp (UTC)</th><th>Trigger</th><th>Settled</th><th>Sharpe (Base→Cand)</th><th>RMSE (Base→Cand)</th><th>Gate</th></tr></thead>"
            f"<tbody>{''.join(upd_rows)}</tbody>"
            "</table>"
        )
    else:
        updates_html = '<p class="sv-ns-muted" style="margin-top:10px;">No gated model update runs logged yet.</p>'

    return (
        '<div class="sv-memory-card">'
        f'<h3>{svg_icon("repeat", tone="pine", size=17)}Prediction Memory &amp; Self-Learning Overview</h3>'
        '<div class="sv-memory-kpi-grid">'
        f'<div class="sv-kpi-box"><span class="sv-kpi-lbl">Total Predictions</span><span class="sv-kpi-val">{total_pred}</span><span class="sv-kpi-sub">Ticker: {int(by_source.get("ticker", 0))} · Chart: {int(by_source.get("chart_image", 0))}</span></div>'
        f'<div class="sv-kpi-box"><span class="sv-kpi-lbl">Status Breakdown</span><span class="sv-kpi-val">{settled_cnt} Settled</span><span class="sv-kpi-sub">Partial: {partial_cnt} · Pending: {pending_cnt} · Exp/Err: {other_cnt}</span></div>'
        f'<div class="sv-kpi-box"><span class="sv-kpi-lbl">5-Bar / 14-Bar Hit Rate</span><span class="sv-kpi-val">{h5_rate:.1f}% / {h14_rate:.1f}%</span><span class="sv-kpi-sub">n5={h5_n} · n14={h14_n} · Overall={overall_hr:.1f}%</span></div>'
        f'<div class="sv-kpi-box"><span class="sv-kpi-lbl">Mean % Error &amp; Quality</span><span class="sv-kpi-val">{mean_pct_err:.2f}%</span><span class="sv-kpi-sub">Contaminated excluded from learning: {contam_cnt}</span></div>'
        "</div>"
        '<div class="sv-ns-subtitle" style="margin-top:12px;">OUTCOME / MISS CATEGORY BREAKDOWN</div>'
        f'<div class="sv-cat-row">{cat_chips}</div>'
        f"{updates_html}"
        "</div>"
    )


def _render_memory_table_html(predictions: List[Dict[str, Any]]) -> str:
    """Renders an HTML-escaped table of recent persisted predictions and settled outcomes."""
    if not predictions:
        return (
            '<div class="sv-memory-card">'
            f'<h3>{svg_icon("chart-bar", tone="pine", size=17)}Recent Predictions &amp; Outcomes</h3>'
            '<p class="sv-ns-muted">No recorded predictions found in SQLite memory.</p>'
            "</div>"
        )

    rows_html: List[str] = []
    for pred in predictions:
        pid = int(pred.get("id", 0))
        created = html.escape(str(pred.get("created_at") or "")[:16].replace("T", " "))
        ticker = html.escape(str(pred.get("ticker") or ""))
        source = html.escape(str(pred.get("source") or "ticker"))
        interval = html.escape(str(pred.get("interval") or "1d"))
        currency = str(pred.get("currency") or "USD")
        sig_lbl = html.escape(str(pred.get("signal_label") or ""))
        obs_px = html.escape(_format_price(float(pred.get("observed_price", 0.0)), currency=currency))
        pred_px = html.escape(_format_price(float(pred.get("predicted_price", 0.0)), currency=currency))
        pred_ret = float(pred.get("predicted_return_pct", 0.0) or 0.0)
        target_d = html.escape(str(pred.get("target_date") or "")[:10])
        status = str(pred.get("status") or "PENDING").upper()
        contam = bool(pred.get("contaminated", 0))

        outcomes = pred.get("outcomes") or {}
        o5 = outcomes.get("signal_5bar")
        o14 = outcomes.get("trajectory_14bar")

        def _fmt_out(o: Optional[Dict[str, Any]]) -> str:
            if not o:
                return '<span class="sv-ns-muted">—</span>'
            cat = html.escape(str(o.get("error_category") or ""))
            act_ret = float(o.get("actual_return_pct", 0.0) or 0.0)
            hit = bool(o.get("directional_hit", 0))
            cls = "sv-sent-bull" if hit else "sv-sent-bear"
            return f'<span class="sv-sent-pill {cls}">{cat} ({act_ret:+.2f}%)</span>'

        st_cls = (
            "sv-sent-bull" if status == "SETTLED"
            else "sv-sent-bear" if status in ("ERROR", "EXPIRED")
            else "sv-sent-neut"
        )
        contam_badge = ' <span class="sv-tag-chip">CONTAM</span>' if contam else ""
        rows_html.append(
            "<tr>"
            f"<td><code>#{pid}</code></td>"
            f"<td><code>{created}</code></td>"
            f"<td><b>{ticker}</b> <span class='sv-ns-muted'>({interval})</span></td>"
            f"<td><code>{source}</code>{contam_badge}</td>"
            f"<td>{sig_lbl}</td>"
            f"<td><code>{obs_px}</code></td>"
            f"<td><code>{pred_px}</code> ({pred_ret:+.2f}%)</td>"
            f"<td><code>{target_d}</code></td>"
            f'<td><span class="sv-sent-pill {st_cls}">{html.escape(status)}</span></td>'
            f"<td>{_fmt_out(o5)}</td>"
            f"<td>{_fmt_out(o14)}</td>"
            "</tr>"
        )

    return (
        '<div class="sv-memory-card">'
        f'<h3>{svg_icon("chart-bar", tone="pine", size=17)}Recent Predictions &amp; Outcomes</h3>'
        '<div class="sv-table-scroll">'
        '<table class="sv-shock-table">'
        "<thead><tr>"
        "<th>ID</th><th>Created (UTC)</th><th>Ticker</th><th>Source</th><th>Signal</th>"
        "<th>Observed</th><th>Predicted (14b)</th><th>Target</th><th>Status</th>"
        "<th>5-Bar Outcome</th><th>14-Bar Outcome</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
        "</div>"
    )


def _load_memory_dashboard_outputs(
    db_path: Union[str, Path, None] = None,
) -> Tuple[str, str]:
    """Reads summary & recent predictions from SQLite cleanly without side effects if missing."""
    resolved = Path(db_path if db_path is not None else SQLITE_DB_PATH)
    if not resolved.exists():
        return _render_memory_summary_html(None), _render_memory_table_html([])
    try:
        with MemoryStore(resolved) as store:
            summary = store.get_learning_summary(recent_updates_limit=10)
            preds = store.list_predictions(limit=25)
        return _render_memory_summary_html(summary), _render_memory_table_html(preds)
    except Exception as exc:
        err_html = _format_banner(
            "warn",
            _banner_item("alert-triangle", "warn", f"<b>Memory Store Read Notice</b> — <code>{html.escape(str(exc))}</code>"),
        )
        return err_html, _render_memory_table_html([])


def _ui_refresh_memory(db_path: Union[str, Path, None] = None) -> Tuple[str, str, str]:
    """Gradio callback to refresh Prediction Memory metrics & table."""
    summary_html, table_html = _load_memory_dashboard_outputs(db_path=db_path)
    banner = _format_banner(
        "info",
        _banner_item("info", "info", "<b>Memory Refreshed</b> — Loaded latest persisted predictions, outcomes, and update logs."),
    )
    return banner, summary_html, table_html


def _ui_settle_due_predictions(
    db_path: Union[str, Path, None] = None,
) -> Tuple[str, str, str]:
    """Gradio callback to settle due 5-bar & 14-bar predictions via PredictionEvaluator."""
    resolved = db_path if db_path is not None else SQLITE_DB_PATH
    try:
        with MemoryStore(resolved) as store:
            evaluator = PredictionEvaluator(store=store, fetcher=MarketDataFetcher)
            stats = evaluator.settle_due_predictions()
            summary = store.get_learning_summary(recent_updates_limit=10)
            preds = store.list_predictions(limit=25)
        msg = (
            f"<b>Settlement Complete</b> — Due: <b>{int(stats.get('due_count', 0))}</b> | "
            f"New Outcomes: <b>{int(stats.get('settled_outcomes', 0))}</b> | "
            f"Fully Settled: <b>{int(stats.get('fully_settled', 0))}</b> | "
            f"Partial: <b>{int(stats.get('partially_settled', 0))}</b> | "
            f"Expired: <b>{int(stats.get('expired', 0))}</b> | "
            f"Errors: <b>{int(stats.get('errors', 0))}</b>."
        )
        kind = "ok" if int(stats.get("errors", 0)) == 0 else "warn"
        icon = "check-circle" if kind == "ok" else "alert-triangle"
        banner = _format_banner(kind, _banner_item(icon, kind, msg))
        return banner, _render_memory_summary_html(summary), _render_memory_table_html(preds)
    except Exception as exc:
        logger.exception("Prediction settlement failed.")
        banner = _format_banner(
            "warn",
            _banner_item("x-circle", "error", f"<b>Settlement Failed</b> — <code>{html.escape(str(exc))}</code>"),
        )
        summary_html, table_html = _load_memory_dashboard_outputs(db_path=resolved)
        return banner, summary_html, table_html


def _ui_run_self_learning_update(
    db_path: Union[str, Path, None] = None,
    models_dir: Union[str, Path, None] = None,
) -> Tuple[str, str, str]:
    """Gradio callback to execute gated self-learning update and reload promoted models."""
    resolved_db = db_path if db_path is not None else SQLITE_DB_PATH
    resolved_models = Path(models_dir) if models_dir is not None else MODELS_DIR
    try:
        with MemoryStore(resolved_db) as store:
            pipeline = SelfLearningPipeline(
                store=store,
                models_dir=resolved_models,
                fetcher=MarketDataFetcher,
            )
            res = pipeline.run_gated_update(trigger_reason="ui_manual")
            summary = store.get_learning_summary(recent_updates_limit=10)
            preds = store.list_predictions(limit=25)

        status = str(res.get("status") or "unknown")
        if status == "promoted":
            with _model_lock:
                classifier.load_model()
                forecaster.load_model()
            banner = _format_banner(
                "ok",
                _banner_item(
                    "check-circle",
                    "ok",
                    f"<b>Self-Learning Update Promoted</b> — Settled: <b>{int(res.get('settled_count', 0))}</b> | "
                    f"Candidate Sharpe: <code>{res.get('candidate_sharpe')}</code> "
                    f"(Baseline: <code>{res.get('baseline_sharpe')}</code>) | "
                    f"Candidate RMSE: <code>{res.get('candidate_rmse')}</code>.",
                ),
            )
        elif status == "skipped_insufficient_settled":
            banner = _format_banner(
                "info",
                _banner_item(
                    "info",
                    "info",
                    f"<b>Update Skipped</b> — Need at least <b>{int(res.get('min_settled', 5))}</b> non-contaminated "
                    f"settled outcomes (currently <b>{int(res.get('settled_count', 0))}</b>).",
                ),
            )
        elif status == "skipped_insufficient_market_data":
            banner = _format_banner(
                "warn",
                _banner_item(
                    "alert-triangle",
                    "warn",
                    "<b>Update Skipped</b> — Insufficient full-history market bars available to evaluate candidate models.",
                ),
            )
        else:
            banner = _format_banner(
                "warn",
                _banner_item(
                    "alert-triangle",
                    "warn",
                    f"<b>Candidate Rejected (Baseline Preserved)</b> — Status: <code>{html.escape(status)}</code> | "
                    f"Sharpe {res.get('baseline_sharpe')} → {res.get('candidate_sharpe')} | "
                    f"RMSE {res.get('baseline_rmse')} → {res.get('candidate_rmse')}.",
                ),
            )
        return banner, _render_memory_summary_html(summary), _render_memory_table_html(preds)
    except Exception as exc:
        logger.exception("Self-learning update failed.")
        banner = _format_banner(
            "warn",
            _banner_item("x-circle", "error", f"<b>Self-Learning Error</b> — <code>{html.escape(str(exc))}</code>"),
        )
        summary_html, table_html = _load_memory_dashboard_outputs(db_path=resolved_db)
        return banner, summary_html, table_html


@spaces.GPU(duration=60)
def _run_gpu_ocr(image_input: Any) -> dict:
    return get_ocr_engine().extract_metadata(image_input, input_is_rgb=True)


@spaces.GPU(duration=60)
def _run_gpu_inference(
    processed_df: pd.DataFrame,
    interval: str,
    active_classifier: Optional[SignalClassifier] = None,
    active_forecaster: Optional[PriceTrajectoryForecaster] = None,
    ticker: str = "",
) -> Tuple[dict, dict]:
    clf = active_classifier if active_classifier is not None else classifier
    fc = active_forecaster if active_forecaster is not None else forecaster
    with _model_lock:
        signal_res = clf.predict_signal(processed_df)
        trajectory_res = fc.forecast_trajectory(
            processed_df, interval=interval, ticker=ticker
        )
    return signal_res, trajectory_res


def _compute_oos_metrics(
    processed_df: pd.DataFrame,
    ticker: str,
    interval: str,
    active_classifier: Optional[SignalClassifier] = None,
) -> Tuple[dict, pd.DataFrame, Optional[float]]:
    """
    Runs an honest out-of-sample evaluation on the last 20% chronological slice
    using **model-predicted signals** (never ground-truth oracle Target labels).
    """
    clf = active_classifier if active_classifier is not None else classifier
    split_idx = int(len(processed_df) * 0.8)
    oos_df = processed_df.iloc[split_idx:].copy()
    if len(oos_df) < 10:
        oos_df = processed_df.copy()

    with _model_lock:
        oos_df["Signal"] = clf.predict_series(oos_df)
    kpis, curve_df = backtester.run_backtest(
        oos_df,
        signal_column="Signal",
        interval=interval,
        ticker=ticker,
        return_curve=True,
    )

    forward_ret = oos_df["Adj Close"].shift(-5) / oos_df["Adj Close"] - 1.0
    valid = forward_ret.notna()
    sigs = oos_df.loc[valid, "Signal"]
    rets = forward_ret.loc[valid]
    active = sigs != 2
    hit_rate: Optional[float] = None
    if active.any():
        bullish_hit = (sigs[active].isin([3, 4])) & (rets[active] > 0)
        bearish_hit = (sigs[active].isin([0, 1])) & (rets[active] < 0)
        hit_rate = round(float((bullish_hit | bearish_hit).mean()) * 100.0, 2)

    return kpis, curve_df, hit_rate


def _empty_equity_fig(
    title: str = "No equity curve available", height: int = 320
) -> go.Figure:
    return _empty_chart_figure(title, height=height)


def _analyze_chart_core(
    image_input: Any,
    override_ticker: str,
    override_timeframe: str,
    overlay_choices: Optional[List[str]] = None,
    full_history: bool = False,
    save_memory: bool = False,
    news_enabled: bool = True,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[str, str, go.Figure, str, go.Figure, str, str, str]:
    """Core chart analysis pipeline returning the 7 primary outputs plus News/Shock HTML."""
    if overlay_choices is None:
        overlay_choices = []

    logger.info("Executing End-to-End Chart Analysis Pipeline...")

    # ── 1. OCR & Vision Extraction ──────────────────────────────────────
    detected_ticker = DEFAULT_TICKER
    detected_tf = DEFAULT_TIMEFRAME
    ocr_price: Optional[float] = None
    ocr_fallback_used = False
    ocr_res: Optional[Dict[str, Any]] = None
    ocr_status = "No Image Uploaded — Using Manual / Default Ticker."

    if image_input is not None:
        progress(0.15, desc="Reading chart header via OCR...")
        try:
            ocr_res = _run_gpu_ocr(image_input)
            detected_ticker = ocr_res["ticker"]
            detected_tf = ocr_res["timeframe"]
            ocr_price = ocr_res.get("observed_price")
            ocr_fallback_used = bool(ocr_res.get("fallback_used", False))
            if ocr_fallback_used:
                ocr_status = (
                    "OCR engine unavailable — defaulted to fallback parameters. "
                    "Use Manual Overrides if analyzing another symbol."
                )
            else:
                ocr_status = (
                    f"OCR Extracted → Ticker: {detected_ticker} | "
                    f"Timeframe: {detected_tf} | Conf: {ocr_res['confidence_score']:.2f}"
                )
            logger.info(ocr_status)
        except Exception as e:
            ocr_fallback_used = True
            ocr_status = f"OCR Parsing Notice: Using fallback parameters ({e})"
            logger.warning(ocr_status)

    cleaned_ticker = (override_ticker or "").strip().upper()
    explicit_user_override = bool(cleaned_ticker and cleaned_ticker != "AUTO-DETECT")
    final_ticker = cleaned_ticker if explicit_user_override else detected_ticker

    cleaned_tf = (override_timeframe or "").strip()
    final_tf = (
        cleaned_tf
        if cleaned_tf and cleaned_tf.upper() != "AUTO-DETECT"
        else detected_tf
    )

    safe_ticker = html.escape(str(final_ticker))
    safe_tf = html.escape(str(final_tf))

    # ── 2. Market Data & News Ingestion ─────────────────────────────────
    fetch_period = (
        get_full_history_period(final_tf)
        if full_history
        else get_recommended_period(final_tf, default_period="2y")
    )
    progress(
        0.30,
        desc=f"Fetching {final_ticker} ({final_tf} · {fetch_period}) market data...",
    )
    if full_history:
        raw_df = MarketDataFetcher.fetch_full_history(
            ticker=final_ticker,
            interval=final_tf,
            use_disk_cache=True,
        )
    else:
        raw_df = MarketDataFetcher.fetch_data(
            ticker=final_ticker,
            period=fetch_period,
            interval=final_tf,
            allow_fallback=False,
        )

    if raw_df.empty:
        error_msg = (
            f"Unable to retrieve market data for `{final_ticker}` (`{final_tf}`). "
            "Please check the ticker symbol or timeframe."
        )
        return (
            f"### {svg_icon('x-circle', tone='error', size=18)}ERROR: No Market Data",
            error_msg,
            _empty_chart_figure(f"No data for {final_ticker} ({final_tf})", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner(
                "warn",
                _banner_item(
                    "alert-triangle",
                    "warn",
                    f"<b>No Market Data</b> — Unable to retrieve market data for "
                    f"<code>{safe_ticker}</code> (<code>{safe_tf}</code>).",
                ),
            ),
            _render_news_shock_html(
                ticker=final_ticker,
                news_enabled=news_enabled,
                news_ctx=None,
                news_adj=None,
                historical_shocks=[],
                empty_note=f"No market data retrieved for {final_ticker} ({final_tf}).",
            ),
        )

    currency = str(raw_df.attrs.get("currency") or "USD").strip() or "USD"

    now_utc_iso = utc_now_iso()
    news_ctx: Dict[str, Any] = {
        "articles": [],
        "news_df": None,
        "sentiment_score": 0.0,
        "sentiment_label": "NEUTRAL",
        "coverage_count": 0,
        "sources_used": [],
        "errors": [],
    }
    if news_enabled:
        progress(0.45, desc=f"Fetching & scoring free financial news for {final_ticker}...")
        try:
            if save_memory:
                with MemoryStore(SQLITE_DB_PATH) as mem_store:
                    news_ctx = NewsEngine(store=mem_store, backend="lexicon").fetch_and_score(
                        final_ticker, max_items=15, as_of=now_utc_iso
                    )
            else:
                news_ctx = NewsEngine(store=None, backend="lexicon").fetch_and_score(
                    final_ticker, max_items=15, as_of=now_utc_iso
                )
        except Exception as exc:
            logger.warning(f"News ingestion failed gracefully for {final_ticker}: {exc}")
            news_ctx["errors"] = [str(exc)]

    progress(0.55, desc="Computing technical indicators, causal shocks & news alignment...")
    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df,
        interval=final_tf,
        ticker=final_ticker,
        adaptive_warmup=True,
        news_df=news_ctx.get("news_df"),
        live_as_of=now_utc_iso,
    )
    if processed_df.empty:
        error_msg = (
            f"Insufficient historical bars for `{final_ticker}` (`{final_tf}`): "
            f"fetched **{len(raw_df)}** rows, which is below the minimum indicator warm-up requirement."
        )
        return (
            f"### {svg_icon('alert-triangle', tone='warn', size=18)}INSUFFICIENT DATA",
            error_msg,
            _empty_chart_figure("Insufficient data for indicator warm-up", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner(
                "warn",
                _banner_item(
                    "alert-triangle",
                    "warn",
                    f"Insufficient historical bars for <code>{safe_ticker}</code> "
                    f"(<code>{safe_tf}</code>): fetched <b>{len(raw_df)}</b> rows, "
                    "which is below the minimum indicator warm-up requirement.",
                ),
            ),
            _render_news_shock_html(
                ticker=final_ticker,
                news_enabled=news_enabled,
                news_ctx=news_ctx,
                news_adj=None,
                historical_shocks=[],
                empty_note=f"Insufficient historical bars ({len(raw_df)} rows) for {final_ticker}.",
            ),
        )

    # ── 3. Sanity Check: OCR Price vs Live Market Price ─────────────────
    live_price = float(raw_df["Adj Close"].iloc[-1])
    banner_messages: List[str] = []
    banner_kind = "info"

    if ocr_price is not None and ocr_price > 0:
        if live_price <= 0:
            banner_kind = "warn"
            banner_messages.append(
                _banner_item(
                    "alert-triangle",
                    "warn",
                    f"<b>Invalid Live Price</b> — Live market close is "
                    f"<code>{html.escape(_format_price(live_price, currency=currency))}</code>; "
                    f"skipping OCR price comparison (OCR read <code>{html.escape(_format_price(ocr_price, currency=currency))}</code>).",
                )
            )
        else:
            price_diff_pct = abs(ocr_price - live_price) / live_price * 100
            if price_diff_pct > 0.5:
                banner_kind = "warn"
                banner_messages.append(
                    _banner_item(
                        "alert-triangle",
                        "warn",
                        f"<b>Price Discrepancy Detected</b> — OCR read "
                        f"<code>{html.escape(_format_price(ocr_price, currency=currency))}</code> "
                        f"but live market shows <code>{html.escape(_format_price(live_price, currency=currency))}</code> "
                        f"(<b>{price_diff_pct:.2f}% difference</b>).",
                    )
                )
            else:
                banner_kind = "ok"
                banner_messages.append(
                    _banner_item(
                        "check-circle",
                        "ok",
                        f"<b>Price In Sync</b> — OCR <code>{html.escape(_format_price(ocr_price, currency=currency))}</code> "
                        f"matches live market <code>{html.escape(_format_price(live_price, currency=currency))}</code> within 0.5% tolerance.",
                    )
                )
    elif ocr_fallback_used and not explicit_user_override:
        banner_kind = "warn"
        banner_messages.append(
            _banner_item(
                "alert-triangle",
                "warn",
                "<b>OCR Fallback Active</b> — EasyOCR could not read the image header; "
                f"using default <code>{safe_ticker}</code> / <code>{safe_tf}</code>.",
            )
        )

    # ── 4. ML / DL Inference ────────────────────────────────────────────
    forecaster_pkl_path = forecaster.model_path.with_suffix(".pkl")
    has_classifier = classifier.model is not None or classifier.model_path.exists()
    has_forecaster = (
        forecaster.model is not None
        or getattr(forecaster, "sklearn_model", None) is not None
        or forecaster.model_path.exists()
        or forecaster.sklearn_path.exists()
        or forecaster_pkl_path.exists()
    )
    if (not has_classifier or not has_forecaster) and len(processed_df) < 25:
        error_msg = (
            f"Insufficient historical bars after indicator warm-up for `{final_ticker}` "
            f"(`{final_tf}`): got **{len(processed_df)}** rows, but cold-start training "
            "requires at least **25** rows when no saved model exists on disk."
        )
        banner_messages.append(
            _banner_item(
                "alert-triangle",
                "warn",
                f"Insufficient historical bars after indicator warm-up for "
                f"<code>{safe_ticker}</code> (<code>{safe_tf}</code>): got <b>{len(processed_df)}</b> rows, "
                "but cold-start training requires at least <b>25</b> rows when no saved model exists on disk.",
            )
        )
        return (
            f"### {svg_icon('alert-triangle', tone='warn', size=18)}INSUFFICIENT HISTORY",
            error_msg,
            _empty_chart_figure("Insufficient history for cold-start training", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
            _render_news_shock_html(
                ticker=final_ticker,
                news_enabled=news_enabled,
                news_ctx=news_ctx,
                news_adj=None,
                historical_shocks=summarize_historical_shocks(processed_df, top_k=5),
                latest_shock=_extract_latest_shock_stats(processed_df),
            ),
        )

    # Resolve per-request active models (in-memory global, fail-closed disk load, or request-local cold-start)
    if classifier.model is not None:
        active_classifier = classifier
    elif classifier.model_path.exists():
        with _model_lock:
            if classifier.model is not None:
                active_classifier = classifier
            elif classifier.load_model():
                active_classifier = classifier
            else:
                error_msg = (
                    f"Checkpoint integrity verification or loading failed for `{classifier.model_path.name}`. "
                    "Refusing to fall back to cold-start training."
                )
                banner_messages.append(
                    _banner_item(
                        "x-circle",
                        "error",
                        f"<b>Checkpoint Integrity Error</b> — Failed to verify or load "
                        f"<code>{html.escape(classifier.model_path.name)}</code>.",
                    )
                )
                return (
                    f"### {svg_icon('x-circle', tone='error', size=18)}CHECKPOINT INTEGRITY ERROR",
                    error_msg,
                    _empty_chart_figure("Checkpoint Integrity Error", height=520),
                    error_msg,
                    _empty_chart_figure("No equity curve available", height=320),
                    error_msg,
                    _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
                    _render_news_shock_html(
                        ticker=final_ticker,
                        news_enabled=news_enabled,
                        news_ctx=news_ctx,
                        news_adj=None,
                        historical_shocks=[],
                        empty_note="Checkpoint integrity check failed.",
                    ),
                )
    else:
        active_classifier = SignalClassifier(
            model_path=classifier.model_path,
            feature_schema=classifier.feature_schema,
        )

    if (
        forecaster.model is not None
        or getattr(forecaster, "sklearn_model", None) is not None
    ):
        active_forecaster = forecaster
    elif (
        forecaster.model_path.exists()
        or forecaster.sklearn_path.exists()
        or forecaster_pkl_path.exists()
    ):
        with _model_lock:
            if (
                forecaster.model is not None
                or getattr(forecaster, "sklearn_model", None) is not None
            ):
                active_forecaster = forecaster
            elif forecaster.load_model():
                active_forecaster = forecaster
            else:
                failed_name = (
                    forecaster.model_path.name
                    if forecaster.model_path.exists()
                    else (
                        forecaster.sklearn_path.name
                        if forecaster.sklearn_path.exists()
                        else forecaster_pkl_path.name
                    )
                )
                error_msg = (
                    f"Checkpoint integrity verification or loading failed for `{failed_name}`. "
                    "Refusing to fall back to cold-start training."
                )
                banner_messages.append(
                    _banner_item(
                        "x-circle",
                        "error",
                        f"<b>Checkpoint Integrity Error</b> — Failed to verify or load "
                        f"<code>{html.escape(failed_name)}</code>.",
                    )
                )
                return (
                    f"### {svg_icon('x-circle', tone='error', size=18)}CHECKPOINT INTEGRITY ERROR",
                    error_msg,
                    _empty_chart_figure("Checkpoint Integrity Error", height=520),
                    error_msg,
                    _empty_chart_figure("No equity curve available", height=320),
                    error_msg,
                    _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
                    _render_news_shock_html(
                        ticker=final_ticker,
                        news_enabled=news_enabled,
                        news_ctx=news_ctx,
                        news_adj=None,
                        historical_shocks=[],
                        empty_note="Checkpoint integrity check failed.",
                    ),
                )
    else:
        active_forecaster = PriceTrajectoryForecaster(
            forecast_horizon=forecaster.forecast_horizon,
            model_path=forecaster.model_path,
            feature_schema=forecaster.feature_schema,
        )
        active_forecaster.sklearn_path = forecaster.sklearn_path

    progress(0.72, desc="Running Signal Classifier & Trajectory Forecaster...")
    try:
        signal_res, trajectory_res = _run_gpu_inference(
            processed_df,
            final_tf,
            active_classifier=active_classifier,
            active_forecaster=active_forecaster,
            ticker=final_ticker,
        )
    except Exception as exc:
        logger.exception("Model inference failed.")
        error_msg = f"Model inference failed: `{exc}`"
        banner_messages.append(
            _banner_item(
                "x-circle",
                "error",
                f"<b>Inference Error</b> — <code>{html.escape(str(exc))}</code>",
            )
        )
        return (
            f"### {svg_icon('x-circle', tone='error', size=18)}INFERENCE ERROR",
            error_msg,
            _empty_chart_figure("Inference Error", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
            _render_news_shock_html(
                ticker=final_ticker,
                news_enabled=news_enabled,
                news_ctx=news_ctx,
                news_adj=None,
                historical_shocks=[],
                empty_note="Model inference error.",
            ),
        )

    trained_ticker = active_classifier.metadata.get("trained_ticker")
    if trained_ticker and trained_ticker not in ("UNKNOWN", "MULTI_ASSET", final_ticker):
        banner_kind = "warn"
        banner_messages.append(
            _banner_item(
                "info",
                "info",
                f"Global checkpoint was trained on <code>{html.escape(str(trained_ticker))}</code>; "
                f"predictions on <code>{safe_ticker}</code> may be less reliable.",
            )
        )

    clf_schema = active_classifier.feature_schema
    fc_schema = active_forecaster.feature_schema
    safe_clf_schema = html.escape(str(clf_schema))
    safe_fc_schema = html.escape(str(fc_schema))
    safe_default_schema = html.escape(str(FEATURE_SCHEMA_VERSION))
    if clf_schema != fc_schema:
        banner_kind = "warn"
        banner_messages.append(
            _banner_item(
                "alert-triangle",
                "warn",
                f"<b>Mixed Feature Schemas</b> — Classifier uses <code>{safe_clf_schema}</code> "
                f"while Forecaster uses <code>{safe_fc_schema}</code>.",
            )
        )
    elif clf_schema != FEATURE_SCHEMA_VERSION or fc_schema != FEATURE_SCHEMA_VERSION:
        banner_kind = "warn"
        banner_messages.append(
            _banner_item(
                "alert-triangle",
                "warn",
                f"<b>Legacy Feature Schema Active</b> — Running <code>{safe_clf_schema}</code> "
                f"checkpoint(s); retrain with <code>{safe_default_schema}</code> for scale-invariant features.",
            )
        )

    # ── 5. Bounded News Adjustment, Consensus & Shock Context ───────────
    historical_shocks = summarize_historical_shocks(processed_df, top_k=5)
    latest_shock = _extract_latest_shock_stats(processed_df)

    if news_enabled:
        adj_res = apply_news_sentiment_adjustment(signal_res, trajectory_res, news_ctx)
        signal_res = adj_res["signal_res"]
        trajectory_res = adj_res["trajectory_res"]
        news_adj = adj_res["news_adjustment_applied"]
    else:
        news_adj = {
            "applied": False,
            "reason": "news_disabled",
            "prob_shift_pct": 0.0,
            "drift_shift_pct": 0.0,
        }

    consensus = evaluate_consensus(signal_res, trajectory_res)

    # ── 6. Prediction Memory Persistence (Optional) ─────────────────────
    saved_pred_id: Optional[int] = None
    is_ocr_fallback_contam = bool(
        image_input is not None and ocr_fallback_used and not explicit_user_override
    )
    is_stale_screenshot_contam = bool(
        ocr_price is not None
        and ocr_price > 0
        and live_price > 0
        and (abs(ocr_price - live_price) / live_price) > 0.05
    )
    contaminated_flag = 1 if (is_ocr_fallback_contam or is_stale_screenshot_contam) else 0

    if save_memory:
        try:
            anchor_iso, sig_target_iso, traj_target_iso = _compute_target_dates_utc(
                processed_df=processed_df,
                trajectory_res=trajectory_res,
                ticker=final_ticker,
                interval=final_tf,
            )
            obs_px = float(trajectory_res["last_observed_price"])
            fc_prices = list(trajectory_res.get("forecast_prices") or [])
            pred_px = float(fc_prices[-1]) if fc_prices else obs_px
            pred_ret_pct = ((pred_px - obs_px) / obs_px) * 100.0 if obs_px > 0 else 0.0
            sig_cls = int(signal_res["signal_class"])
            pred_dir = (
                "BULLISH" if sig_cls in (3, 4)
                else "BEARISH" if sig_cls in (0, 1)
                else "NEUTRAL"
            )
            clf_type = active_classifier.metadata.get(
                "model_type",
                type(active_classifier.model).__name__
                if active_classifier.model is not None
                else "unknown",
            )
            news_payload = {
                "sentiment_score": float(news_ctx.get("sentiment_score", 0.0) or 0.0),
                "sentiment_label": str(news_ctx.get("sentiment_label") or "NEUTRAL"),
                "coverage_count": int(news_ctx.get("coverage_count", 0) or 0),
                "sources_used": list(news_ctx.get("sources_used") or []),
                "news_adjustment_applied": news_adj,
                "headlines": [
                    {
                        "title": a.get("title"),
                        "source": a.get("source"),
                        "published_at": a.get("published_at"),
                        "sentiment_score": a.get("sentiment_score"),
                    }
                    for a in (news_ctx.get("articles") or [])[:5]
                ],
            }
            anom_payload = dict(latest_shock)
            anom_payload["historical_shocks"] = historical_shocks

            with MemoryStore(SQLITE_DB_PATH) as mem_store:
                saved_pred_id = mem_store.save_prediction(
                    source="chart_image" if image_input is not None else "ticker",
                    ticker=final_ticker,
                    currency=currency,
                    interval=final_tf,
                    signal_horizon_bars=5,
                    signal_target_date=sig_target_iso,
                    horizon_bars=int(trajectory_res.get("horizon_steps", 14)),
                    anchor_date=anchor_iso,
                    target_date=traj_target_iso,
                    observed_price=obs_px,
                    predicted_price=pred_px,
                    predicted_return_pct=pred_ret_pct,
                    predicted_direction=pred_dir,
                    signal_class=sig_cls,
                    signal_label=str(signal_res["signal_label"]),
                    confidence_score=float(signal_res["confidence_score"]),
                    model_version=f"{active_forecaster._backend}:{clf_type}",
                    feature_schema=clf_schema if clf_schema == fc_schema else f"{clf_schema}|{fc_schema}",
                    predicted_trajectory=fc_prices,
                    news_context=news_payload,
                    anomaly_context=anom_payload,
                    ocr_metadata=ocr_res if image_input is not None else None,
                    contaminated=contaminated_flag,
                )
        except Exception as exc:
            logger.warning(f"Failed to persist prediction to MemoryStore: {exc}")

    sanity_banner = (
        _format_banner(banner_kind, " &nbsp;|&nbsp; ".join(banner_messages))
        if banner_messages
        else ""
    )

    progress(0.88, desc="Running out-of-sample strategy backtest...")
    kpis, curve_df, hit_rate = _compute_oos_metrics(
        processed_df,
        final_ticker,
        final_tf,
        active_classifier=active_classifier,
    )

    # ── 7. Format UI Outputs ────────────────────────────────────────────
    probs = signal_res["class_probabilities"]
    bullish_prob = probs.get("BUY", 0.0) + probs.get("STRONG BUY", 0.0)
    signal_label = signal_res["signal_label"]
    confidence = signal_res["confidence_score"]
    unc_scale = trajectory_res.get("uncertainty_scale", 1.5)

    signal_tone = (
        "ok" if "BUY" in signal_label.upper()
        else "error" if "SELL" in signal_label.upper()
        else "warn"
    )
    signal_badge = (
        f"### {svg_icon('activity', tone=signal_tone, size=19)}PREDICTED SIGNAL: **{signal_label}** "
        f"(Conf: {confidence:.1f}% · {bullish_prob:.1f}% Bullish Mass)\n"
        f"**Ensemble Consensus:** {consensus_badge_html(consensus['status'], consensus['badge'])} — "
        f"*{consensus['explanation']}*"
    )

    last_actual_price = float(trajectory_res["last_observed_price"])
    clf_model_name = (
        type(active_classifier.model).__name__
        if active_classifier.model is not None
        else "None"
    )
    hist_label = (
        f"Full Listing (`{len(raw_df)}` raw / `{len(processed_df)}` proc)"
        if full_history
        else f"`{fetch_period}` (`{len(raw_df)}` raw / `{len(processed_df)}` proc)"
    )
    mem_line = (
        f"\n\n**Prediction Memory:** Saved `#{saved_pred_id}`"
        f"{' *(Contaminated)*' if contaminated_flag else ''}"
        if saved_pred_id is not None
        else ""
    )
    metadata_summary = (
        f"**Active Ticker:** `{final_ticker}` | **Timeframe:** `{final_tf.upper()}` | **Currency:** `{currency}`\n\n"
        f"**Last Actual Price:** `{_format_price(last_actual_price, currency=currency)}`\n\n"
        f"**History Window:** {hist_label}\n\n"
        f"**Model Backend:** `{active_forecaster._backend.upper()}` (`±{unc_scale:.2f}σ`) | "
        f"`{active_classifier.metadata.get('model_type', clf_model_name)}`\n\n"
        f"**Feature Schemas:** Classifier `{clf_schema}` | Forecaster `{fc_schema}`\n\n"
        f"**OCR Status:** *{ocr_status}*"
        f"{mem_line}"
    )

    risk_metrics = calculate_risk_metrics(trajectory_res, signal_label=signal_label)
    risk_card_md = format_risk_card(risk_metrics, currency=currency)

    plotly_fig = create_plotly_forecast_chart(
        ticker=final_ticker,
        timeframe=final_tf,
        trajectory=trajectory_res,
        signal_label=signal_label,
        processed_df=processed_df,
        raw_df=raw_df,
        overlay_choices=overlay_choices,
        risk_metrics=risk_metrics,
        currency=currency,
    )
    equity_fig = create_equity_curve_chart(
        curve_df, ticker=final_ticker, currency=currency
    )

    pf_val = kpis["profit_factor"]
    pf_display = "∞" if np.isinf(pf_val) else f"{pf_val:.2f}"
    hit_display = f"{hit_rate:.1f}%" if hit_rate is not None else "N/A (all neutral)"

    wf_block = ""
    saved_summary = _load_training_summary()
    if saved_summary and "walk_forward" in saved_summary:
        wf = saved_summary["walk_forward"]
        wf_block = (
            f"\n\n#### {svg_icon('repeat', tone='info', size=15)}Stored Walk-Forward Validation ({wf.get('n_splits')} folds · `{wf.get('feature_schema')}`)\n"
            f"- **Mean Sharpe:** `{wf.get('mean_sharpe_ratio')}` | "
            f"**Mean Return:** `{wf.get('mean_return_pct')}%` | "
            f"**Mean MDD:** `{wf.get('mean_max_drawdown_pct')}%` | "
            f"**Mean Hit Rate:** `{wf.get('mean_directional_hit_rate_pct')}%`"
        )

    backtest_markdown = (
        f"### {svg_icon('chart-bar', tone='pine', size=18)}Out-of-Sample Strategy Backtest (Predicted Signals · Last 20% Holdout)\n"
        f"- **Strategy Total Return:** `{kpis['strategy_total_return_pct']}%`"
        f" *(vs. Buy-and-Hold: `{kpis['benchmark_hold_return_pct']}%`)*\n"
        f"- **Annualized Sharpe / Sortino:** `{kpis['sharpe_ratio']}` / `{kpis['sortino_ratio']}`\n"
        f"- **Maximum Drawdown (MDD):** `{kpis['max_drawdown_pct']}%`\n"
        f"- **Closed Trades / Win Rate:** `{kpis['total_trades']}` / `{kpis['win_rate_pct']}%`\n"
        f"- **Profit Factor:** `{pf_display}`\n"
        f"- **5-Bar Directional Hit Rate (Active Signals):** `{hit_display}`\n"
        f"- **Class Probabilities:** `{probs}`"
        f"{wf_block}\n\n"
        f"*Note: Simulated on predicted signals using 0.1% per-side fees, close-to-close execution. "
        f"Not financial advice.*"
    )

    news_shock_html = _render_news_shock_html(
        ticker=final_ticker,
        news_enabled=news_enabled,
        news_ctx=news_ctx,
        news_adj=news_adj,
        historical_shocks=historical_shocks,
        latest_shock=latest_shock,
    )

    progress(1.0, desc="Complete!")
    return (
        signal_badge,
        metadata_summary,
        plotly_fig,
        backtest_markdown,
        equity_fig,
        risk_card_md,
        sanity_banner,
        news_shock_html,
    )


def analyze_chart_pipeline(
    image_input: Any,
    override_ticker: str,
    override_timeframe: str,
    overlay_choices: Optional[List[str]] = None,
    full_history: bool = False,
    save_memory: bool = False,
    news_enabled: bool = True,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[str, str, go.Figure, str, go.Figure, str, str]:
    """Preserved 7-tuple analysis contract for programmatic callers and unit tests."""
    res = _analyze_chart_core(
        image_input=image_input,
        override_ticker=override_ticker,
        override_timeframe=override_timeframe,
        overlay_choices=overlay_choices,
        full_history=full_history,
        save_memory=save_memory,
        news_enabled=news_enabled,
        progress=progress,
    )
    return res[:7]


def _ui_analyze_chart_pipeline(
    image_input: Any,
    override_ticker: str,
    override_timeframe: str,
    overlay_choices: Optional[List[str]] = None,
    full_history: bool = True,
    save_memory: bool = True,
    news_enabled: bool = True,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[str, str, go.Figure, str, go.Figure, str, str, str]:
    """Gradio UI wrapper enabling full history, memory persistence, and News/Shock panel."""
    return _analyze_chart_core(
        image_input=image_input,
        override_ticker=override_ticker,
        override_timeframe=override_timeframe,
        overlay_choices=overlay_choices,
        full_history=bool(full_history),
        save_memory=bool(save_memory),
        news_enabled=bool(news_enabled),
        progress=progress,
    )


def _ui_refresh_memory_if_saved(save_memory: bool) -> Tuple[str, str]:
    """Silently updates Prediction Memory views after an analysis run when persisted."""
    return _load_memory_dashboard_outputs()


def build_gradio_ui() -> gr.Blocks:
    """Constructs the botanical editorial fintech dashboard."""
    sample_images = sorted([str(p) for p in SAMPLE_CHARTS_DIR.glob("*.png")])
    intl_choices = list(
        dict.fromkeys(
            ["AUTO-DETECT"]
            + FALLBACK_TICKERS
            + ["RELIANCE.NS", "AZN.L", "7203.T", "SAP.DE", "0700.HK"]
        )
    )
    init_mem_summary, init_mem_table = _load_memory_dashboard_outputs()

    with gr.Blocks(title="Stock Vision Predictor") as demo:
        # Animated topographic ribbon wave backdrop (fixed, behind all UI cards)
        gr.HTML(build_wave_backdrop_html(), elem_id="sv-backdrop-wrap")

        # Floating pill navigation bar & compact editorial hero
        gr.HTML(build_topbar_and_hero_html(), elem_id="sv-header-wrap")

        with gr.Tabs(elem_id="sv-main-tabs"):
            with gr.Tab("Market & Chart Analysis", elem_id="sv-analysis-tab"):
                with gr.Row(equal_height=False, elem_id="sv-workspace"):
                    # ZONE A — Left Controls Rail
                    with gr.Column(
                        scale=3,
                        min_width=310,
                        elem_id="sv-controls-col",
                        elem_classes="panel-card",
                    ):
                        gr.Markdown("01 · INPUT & CONTROLS", elem_classes="section-label")

                        image_input = gr.Image(
                            label="TradingView Screenshot (Upload / Paste)",
                            type="numpy",
                            sources=["upload", "clipboard"],
                            height=220,
                            elem_classes="input-image-wrap",
                        )

                        with gr.Accordion(
                            "Manual Overrides (Optional)",
                            open=False,
                            elem_classes="overrides-accordion",
                        ):
                            override_ticker = gr.Dropdown(
                                choices=intl_choices,
                                value="AUTO-DETECT",
                                allow_custom_value=True,
                                label="Override Ticker Symbol (US, .NS, .L, .T, .DE, Crypto)",
                            )
                            override_tf = gr.Dropdown(
                                choices=["AUTO-DETECT"] + SUPPORTED_TIMEFRAMES,
                                value="AUTO-DETECT",
                                label="Override Timeframe Interval",
                            )

                        gr.Markdown("02 · CHART OVERLAYS & PIPELINE", elem_classes="section-label")
                        overlay_checks = gr.CheckboxGroup(
                            choices=["EMA20", "EMA50"],
                            value=[],
                            label="Select EMA overlays to render on the chart",
                            info="Volume and RSI (14) are always displayed below the chart.",
                            elem_classes="overlay-checks",
                        )

                        full_history_check = gr.Checkbox(
                            value=True,
                            label="Full Listing History (Since IPO)",
                            elem_classes="pipeline-check",
                        )
                        save_memory_check = gr.Checkbox(
                            value=True,
                            label="Save to Prediction Memory",
                            elem_classes="pipeline-check",
                        )
                        news_enabled_check = gr.Checkbox(
                            value=True,
                            label="Include Free Financial News",
                            elem_classes="pipeline-check",
                        )

                        submit_btn = gr.Button(
                            "Analyze Chart & Forecast →",
                            variant="primary",
                            size="lg",
                            elem_id="analyze-btn",
                        )

                        if sample_images:
                            gr.Examples(
                                examples=[[p] for p in sample_images[:5]],
                                inputs=[image_input],
                                label="Sample TradingView Charts",
                            )

                    # ZONE B — Right Analytics Stage
                    with gr.Column(scale=7, min_width=320, elem_id="sv-results-col"):
                        # Single dedicated StatusTracker host so progress never duplicates across output cards
                        progress_host = gr.HTML("", elem_id="sv-progress-host", show_label=False)

                        sanity_output = gr.HTML("", elem_id="sanity-banner")

                        with gr.Row(elem_classes="output-row", equal_height=True):
                            with gr.Column(scale=6, min_width=240):
                                signal_output = gr.Markdown(
                                    "### PREDICTED SIGNAL: *Awaiting Analysis...*\n"
                                    "Upload a chart screenshot or pick a ticker override to generate a 5-class signal and consensus check.",
                                    elem_id="signal-zone",
                                )
                            with gr.Column(scale=4, min_width=220):
                                metadata_output = gr.Markdown(
                                    "**Session Status:** `STANDBY`\n\n"
                                    "*Upload an image or choose a Manual Override and click Analyze.*",
                                    elem_id="metadata-zone",
                                )

                        risk_output = gr.Markdown(
                            "### Risk Management Levels\n*Run analysis to calculate Stop-Loss, Take-Profit, and Risk : Reward levels.*",
                            elem_id="risk-card",
                        )

                        forecast_chart = gr.Plot(
                            value=create_awaiting_forecast_figure(),
                            label="Institutional Forecast Terminal",
                            elem_id="chart-container",
                        )

                        news_shock_output = gr.HTML(
                            _render_news_shock_html(
                                ticker=DEFAULT_TICKER,
                                news_enabled=True,
                                news_ctx=None,
                                news_adj=None,
                                historical_shocks=[],
                                empty_note="Run an analysis to inspect free financial news sentiment and pre-archive historical shock drivers.",
                            ),
                            elem_id="news-shock-card",
                        )

                        with gr.Accordion(
                            "Out-of-Sample Backtesting KPIs & Equity Curve",
                            open=False,
                            elem_id="backtest-accordion",
                        ):
                            with gr.Tabs():
                                with gr.Tab("KPI Report"):
                                    backtest_output = gr.Markdown(
                                        "*Out-of-sample strategy backtest metrics will appear here after analysis.*"
                                    )
                                with gr.Tab("Equity Curve & Drawdown"):
                                    equity_chart = gr.Plot(
                                        value=_empty_equity_fig("Run analysis to generate equity curve"),
                                        label="Out-of-Sample Equity Curve",
                                    )

            with gr.Tab("Prediction Memory & Self-Learning", elem_id="sv-memory-tab"):
                with gr.Row(elem_classes="sv-action-bar"):
                    refresh_memory_btn = gr.Button(
                        "Refresh Memory & Metrics",
                        variant="secondary",
                        elem_id="refresh-memory-btn",
                    )
                    settle_btn = gr.Button(
                        "Settle Due Predictions",
                        variant="secondary",
                        elem_id="settle-predictions-btn",
                    )
                    update_btn = gr.Button(
                        "Run Gated Self-Learning Update",
                        variant="primary",
                        elem_id="self-learning-update-btn",
                    )

                memory_action_banner = gr.HTML("", elem_id="memory-action-banner")
                memory_summary_output = gr.HTML(
                    init_mem_summary,
                    elem_id="memory-summary-card",
                )
                memory_table_output = gr.HTML(
                    init_mem_table,
                    elem_id="memory-table-card",
                )

        submit_btn.click(
            fn=_ui_analyze_chart_pipeline,
            inputs=[
                image_input,
                override_ticker,
                override_tf,
                overlay_checks,
                full_history_check,
                save_memory_check,
                news_enabled_check,
            ],
            outputs=[
                signal_output,
                metadata_output,
                forecast_chart,
                backtest_output,
                equity_chart,
                risk_output,
                sanity_output,
                news_shock_output,
            ],
            show_progress="full",
            show_progress_on=[progress_host],
        ).then(
            fn=_ui_refresh_memory_if_saved,
            inputs=[save_memory_check],
            outputs=[memory_summary_output, memory_table_output],
            show_progress="hidden",
        )

        refresh_memory_btn.click(
            fn=lambda: _ui_refresh_memory(),
            inputs=[],
            outputs=[memory_action_banner, memory_summary_output, memory_table_output],
            show_progress="minimal",
        )
        settle_btn.click(
            fn=lambda: _ui_settle_due_predictions(),
            inputs=[],
            outputs=[memory_action_banner, memory_summary_output, memory_table_output],
            show_progress="minimal",
        )
        update_btn.click(
            fn=lambda: _ui_run_self_learning_update(),
            inputs=[],
            outputs=[memory_action_banner, memory_summary_output, memory_table_output],
            show_progress="minimal",
        )

        gr.HTML(build_footer_html(), elem_id="sv-footer-wrap")

    return demo


if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    in_browser = os.getenv("GRADIO_INBROWSER", "0").lower() in ("1", "true", "yes")

    ui = build_gradio_ui()
    ui.launch(
        server_name=server_name,
        server_port=server_port,
        inbrowser=in_browser,
        share=False,
        theme=build_gradio_theme(),
        css=CUSTOM_CSS,
        head=CUSTOM_HEAD,
    )
