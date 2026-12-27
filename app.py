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
from typing import Any, List, Optional, Tuple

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
    MODELS_DIR,
    SAMPLE_CHARTS_DIR,
    SUPPORTED_TIMEFRAMES,
    get_recommended_period,
)
from src.data.fetcher import MarketDataFetcher
from src.data.indicators import TechnicalIndicatorEngine
from src.models.consensus import evaluate_consensus
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.signal_classifier import SignalClassifier
from src.ui.charts import (
    _empty_chart_figure,
    calculate_risk_metrics,
    create_equity_curve_chart,
    create_plotly_forecast_chart,
    format_risk_card,
)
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


def _format_price(price: float) -> str:
    decimals = 4 if abs(float(price)) < 10.0 else 2
    return f"${float(price):,.{decimals}f}"


@spaces.GPU(duration=60)
def _run_gpu_ocr(image_input: Any) -> dict:
    return get_ocr_engine().extract_metadata(image_input, input_is_rgb=True)


@spaces.GPU(duration=60)
def _run_gpu_inference(
    processed_df: pd.DataFrame,
    interval: str,
    active_classifier: Optional[SignalClassifier] = None,
    active_forecaster: Optional[PriceTrajectoryForecaster] = None,
) -> Tuple[dict, dict]:
    clf = active_classifier if active_classifier is not None else classifier
    fc = active_forecaster if active_forecaster is not None else forecaster
    with _model_lock:
        signal_res = clf.predict_signal(processed_df)
        trajectory_res = fc.forecast_trajectory(processed_df, interval=interval)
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


def analyze_chart_pipeline(
    image_input: Any,
    override_ticker: str,
    override_timeframe: str,
    overlay_choices: Optional[List[str]] = None,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[str, str, go.Figure, str, go.Figure, str, str]:
    """Main application pipeline triggered by Gradio submit button."""
    if overlay_choices is None:
        overlay_choices = []

    logger.info("Executing End-to-End Chart Analysis Pipeline...")

    # ── 1. OCR & Vision Extraction ──────────────────────────────────────
    detected_ticker = DEFAULT_TICKER
    detected_tf = DEFAULT_TIMEFRAME
    ocr_price: Optional[float] = None
    ocr_fallback_used = False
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
    final_ticker = (
        cleaned_ticker
        if cleaned_ticker and cleaned_ticker != "AUTO-DETECT"
        else detected_ticker
    )
    cleaned_tf = (override_timeframe or "").strip()
    final_tf = (
        cleaned_tf
        if cleaned_tf and cleaned_tf.upper() != "AUTO-DETECT"
        else detected_tf
    )

    safe_ticker = html.escape(str(final_ticker))
    safe_tf = html.escape(str(final_tf))

    # ── 2. Market Data & Feature Engineering ────────────────────────────
    fetch_period = get_recommended_period(final_tf, default_period="2y")
    progress(0.35, desc=f"Fetching {final_ticker} ({final_tf} · {fetch_period}) market data...")
    raw_df = MarketDataFetcher.fetch_data(
        ticker=final_ticker, period=fetch_period, interval=final_tf, allow_fallback=False
    )
    if raw_df.empty:
        error_msg = (
            f"Unable to retrieve market data for `{final_ticker}` (`{final_tf}`). "
            "Please check the ticker symbol or timeframe."
        )
        return (
            "### ❌ ERROR: No Market Data",
            error_msg,
            _empty_chart_figure(f"No data for {final_ticker} ({final_tf})", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner(
                "warn",
                f"⚠️ <b>No Market Data</b> — Unable to retrieve market data for "
                f"<code>{safe_ticker}</code> (<code>{safe_tf}</code>).",
            ),
        )

    progress(0.55, desc="Computing technical indicators (v1 + v2 stationary)...")
    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval=final_tf, ticker=final_ticker
    )
    if processed_df.empty:
        error_msg = (
            f"Insufficient historical bars for `{final_ticker}` (`{final_tf}`): "
            f"fetched **{len(raw_df)}** rows, but EMA200 requires at least **200** bars."
        )
        return (
            "### ⚠️ INSUFFICIENT DATA",
            error_msg,
            _empty_chart_figure("Insufficient data for EMA200 warm-up", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner(
                "warn",
                f"⚠️ Insufficient historical bars for <code>{safe_ticker}</code> "
                f"(<code>{safe_tf}</code>): fetched <b>{len(raw_df)}</b> rows, "
                "but EMA200 requires at least <b>200</b> bars.",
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
                f"⚠️ <b>Invalid Live Price</b> — Live market close is "
                f"<code>{html.escape(_format_price(live_price))}</code>; "
                f"skipping OCR price comparison (OCR read <code>{html.escape(_format_price(ocr_price))}</code>)."
            )
        else:
            price_diff_pct = abs(ocr_price - live_price) / live_price * 100
            if price_diff_pct > 0.5:
                banner_kind = "warn"
                banner_messages.append(
                    f"⚠️ <b>Price Discrepancy Detected</b> — OCR read "
                    f"<code>{html.escape(_format_price(ocr_price))}</code> "
                    f"but live market shows <code>{html.escape(_format_price(live_price))}</code> "
                    f"(<b>{price_diff_pct:.2f}% difference</b>)."
                )
            else:
                banner_kind = "ok"
                banner_messages.append(
                    f"✅ <b>Price In Sync</b> — OCR <code>{html.escape(_format_price(ocr_price))}</code> "
                    f"matches live market <code>{html.escape(_format_price(live_price))}</code> within 0.5% tolerance."
                )
    elif ocr_fallback_used and (not cleaned_ticker or cleaned_ticker == "AUTO-DETECT"):
        banner_kind = "warn"
        banner_messages.append(
            "⚠️ <b>OCR Fallback Active</b> — EasyOCR could not read the image header; "
            f"using default <code>{safe_ticker}</code> / <code>{safe_tf}</code>."
        )

    # ── 4. ML / DL Inference ────────────────────────────────────────────
    has_classifier = classifier.model is not None or classifier.model_path.exists()
    has_forecaster = (
        forecaster.model is not None
        or getattr(forecaster, "sklearn_model", None) is not None
        or forecaster.model_path.exists()
        or forecaster.sklearn_path.exists()
    )
    if (not has_classifier or not has_forecaster) and len(processed_df) < 25:
        error_msg = (
            f"Insufficient historical bars after indicator warm-up for `{final_ticker}` "
            f"(`{final_tf}`): got **{len(processed_df)}** rows, but cold-start training "
            "requires at least **25** rows when no saved model exists on disk."
        )
        banner_messages.append(
            f"⚠️ Insufficient historical bars after indicator warm-up for "
            f"<code>{safe_ticker}</code> (<code>{safe_tf}</code>): got <b>{len(processed_df)}</b> rows, "
            "but cold-start training requires at least <b>25</b> rows when no saved model exists on disk."
        )
        return (
            "### ⚠️ INSUFFICIENT HISTORY",
            error_msg,
            _empty_chart_figure("Insufficient history for cold-start training", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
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
                    f"❌ <b>Checkpoint Integrity Error</b> — Failed to verify or load "
                    f"<code>{html.escape(classifier.model_path.name)}</code>."
                )
                return (
                    "### ❌ CHECKPOINT INTEGRITY ERROR",
                    error_msg,
                    _empty_chart_figure("Checkpoint Integrity Error", height=520),
                    error_msg,
                    _empty_chart_figure("No equity curve available", height=320),
                    error_msg,
                    _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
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
    elif forecaster.model_path.exists() or forecaster.sklearn_path.exists():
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
                    else forecaster.sklearn_path.name
                )
                error_msg = (
                    f"Checkpoint integrity verification or loading failed for `{failed_name}`. "
                    "Refusing to fall back to cold-start training."
                )
                banner_messages.append(
                    f"❌ <b>Checkpoint Integrity Error</b> — Failed to verify or load "
                    f"<code>{html.escape(failed_name)}</code>."
                )
                return (
                    "### ❌ CHECKPOINT INTEGRITY ERROR",
                    error_msg,
                    _empty_chart_figure("Checkpoint Integrity Error", height=520),
                    error_msg,
                    _empty_chart_figure("No equity curve available", height=320),
                    error_msg,
                    _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
                )
    else:
        active_forecaster = PriceTrajectoryForecaster(
            forecast_horizon=forecaster.forecast_horizon,
            model_path=forecaster.model_path,
            feature_schema=forecaster.feature_schema,
        )
        active_forecaster.sklearn_path = forecaster.sklearn_path

    progress(0.72, desc="Running Signal Classifier & BiLSTM MC-Dropout forecast...")
    try:
        signal_res, trajectory_res = _run_gpu_inference(
            processed_df,
            final_tf,
            active_classifier=active_classifier,
            active_forecaster=active_forecaster,
        )
    except Exception as exc:
        logger.exception("Model inference failed.")
        error_msg = f"Model inference failed: `{exc}`"
        banner_messages.append(
            f"❌ <b>Inference Error</b> — <code>{html.escape(str(exc))}</code>"
        )
        return (
            "### ❌ INFERENCE ERROR",
            error_msg,
            _empty_chart_figure("Inference Error", height=520),
            error_msg,
            _empty_chart_figure("No equity curve available", height=320),
            error_msg,
            _format_banner("warn", " &nbsp;|&nbsp; ".join(banner_messages)),
        )

    trained_ticker = active_classifier.metadata.get("trained_ticker")
    if trained_ticker and trained_ticker not in ("UNKNOWN", "MULTI_ASSET", final_ticker):
        banner_kind = "warn"
        banner_messages.append(
            f"ℹ️ Global checkpoint was trained on <code>{html.escape(str(trained_ticker))}</code>; "
            f"predictions on <code>{safe_ticker}</code> may be less reliable."
        )

    clf_schema = active_classifier.feature_schema
    fc_schema = active_forecaster.feature_schema
    safe_clf_schema = html.escape(str(clf_schema))
    safe_fc_schema = html.escape(str(fc_schema))
    safe_default_schema = html.escape(str(FEATURE_SCHEMA_VERSION))
    if clf_schema != fc_schema:
        banner_kind = "warn"
        banner_messages.append(
            f"⚠️ <b>Mixed Feature Schemas</b> — Classifier uses <code>{safe_clf_schema}</code> "
            f"while Forecaster uses <code>{safe_fc_schema}</code>."
        )
    elif clf_schema != FEATURE_SCHEMA_VERSION or fc_schema != FEATURE_SCHEMA_VERSION:
        banner_kind = "warn"
        banner_messages.append(
            f"⚠️ <b>Legacy Feature Schema Active</b> — Running <code>{safe_clf_schema}</code> "
            f"checkpoint(s); retrain with <code>{safe_default_schema}</code> for scale-invariant features."
        )

    sanity_banner = (
        _format_banner(banner_kind, " &nbsp;|&nbsp; ".join(banner_messages))
        if banner_messages
        else ""
    )

    # ── 5. Consensus & Honest Out-of-Sample Backtest ────────────────────
    consensus = evaluate_consensus(signal_res, trajectory_res)
    progress(0.88, desc="Running out-of-sample strategy backtest...")
    kpis, curve_df, hit_rate = _compute_oos_metrics(
        processed_df,
        final_ticker,
        final_tf,
        active_classifier=active_classifier,
    )

    # ── 6. Format UI Outputs ────────────────────────────────────────────
    probs = signal_res["class_probabilities"]
    bullish_prob = probs.get("BUY", 0.0) + probs.get("STRONG BUY", 0.0)
    signal_label = signal_res["signal_label"]
    confidence = signal_res["confidence_score"]
    unc_scale = trajectory_res.get("uncertainty_scale", 1.5)

    signal_badge = (
        f"### 🚨 PREDICTED SIGNAL: **{signal_label}** "
        f"(Conf: {confidence:.1f}% · {bullish_prob:.1f}% Bullish Mass)\n"
        f"**Ensemble Consensus:** {consensus['badge']} — *{consensus['explanation']}*"
    )

    last_actual_price = float(trajectory_res["last_observed_price"])
    clf_model_name = (
        type(active_classifier.model).__name__
        if active_classifier.model is not None
        else "None"
    )
    metadata_summary = (
        f"**Active Ticker:** `{final_ticker}` | **Timeframe:** `{final_tf.upper()}`\n\n"
        f"**Last Actual Price:** `{_format_price(last_actual_price)}`\n\n"
        f"**Model Backend:** `{active_forecaster._backend.upper()}` (`±{unc_scale:.2f}σ`) | "
        f"`{active_classifier.metadata.get('model_type', clf_model_name)}`\n\n"
        f"**Feature Schemas:** Classifier `{clf_schema}` | Forecaster `{fc_schema}`\n\n"
        f"**OCR Status:** *{ocr_status}*"
    )

    risk_metrics = calculate_risk_metrics(trajectory_res, signal_label=signal_label)
    risk_card_md = format_risk_card(risk_metrics)

    plotly_fig = create_plotly_forecast_chart(
        ticker=final_ticker,
        timeframe=final_tf,
        trajectory=trajectory_res,
        signal_label=signal_label,
        processed_df=processed_df,
        raw_df=raw_df,
        overlay_choices=overlay_choices,
        risk_metrics=risk_metrics,
    )
    equity_fig = create_equity_curve_chart(curve_df, ticker=final_ticker)

    pf_val = kpis["profit_factor"]
    pf_display = "∞" if np.isinf(pf_val) else f"{pf_val:.2f}"
    hit_display = f"{hit_rate:.1f}%" if hit_rate is not None else "N/A (all neutral)"

    wf_block = ""
    saved_summary = _load_training_summary()
    if saved_summary and "walk_forward" in saved_summary:
        wf = saved_summary["walk_forward"]
        wf_block = (
            f"\n\n#### 🔁 Stored Walk-Forward Validation ({wf.get('n_splits')} folds · `{wf.get('feature_schema')}`)\n"
            f"- **Mean Sharpe:** `{wf.get('mean_sharpe_ratio')}` | "
            f"**Mean Return:** `{wf.get('mean_return_pct')}%` | "
            f"**Mean MDD:** `{wf.get('mean_max_drawdown_pct')}%` | "
            f"**Mean Hit Rate:** `{wf.get('mean_directional_hit_rate_pct')}%`"
        )

    backtest_markdown = (
        f"### 📊 Out-of-Sample Strategy Backtest (Predicted Signals · Last 20% Holdout)\n"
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

    progress(1.0, desc="Complete!")
    return (
        signal_badge,
        metadata_summary,
        plotly_fig,
        backtest_markdown,
        equity_fig,
        risk_card_md,
        sanity_banner,
    )


def build_gradio_ui() -> gr.Blocks:
    """Constructs the botanical editorial fintech dashboard."""
    sample_images = sorted([str(p) for p in SAMPLE_CHARTS_DIR.glob("*.png")])

    with gr.Blocks(title="Stock Vision Predictor") as demo:
        # Animated topographic ribbon wave backdrop (fixed, behind all UI cards)
        gr.HTML(build_wave_backdrop_html(), elem_id="sv-backdrop-wrap")

        # Floating pill navigation bar & compact editorial hero
        gr.HTML(build_topbar_and_hero_html(), elem_id="sv-header-wrap")

        with gr.Row(equal_height=False, elem_id="sv-workspace"):
            # ZONE A — Left Controls Rail
            with gr.Column(scale=3, elem_classes="panel-card"):
                gr.Markdown("01 · INPUT & CONTROLS", elem_classes="section-label")

                image_input = gr.Image(
                    label="Upload TradingView Screenshot (Drag & Drop)",
                    type="numpy",
                    height=240,
                    elem_classes="input-image-wrap",
                )

                with gr.Accordion(
                    "Manual Overrides (Optional)",
                    open=False,
                    elem_classes="overrides-accordion",
                ):
                    override_ticker = gr.Dropdown(
                        choices=["AUTO-DETECT"] + FALLBACK_TICKERS,
                        value="AUTO-DETECT",
                        allow_custom_value=True,
                        label="Override Ticker Symbol (type any yfinance symbol)",
                    )
                    override_tf = gr.Dropdown(
                        choices=["AUTO-DETECT"] + SUPPORTED_TIMEFRAMES,
                        value="AUTO-DETECT",
                        label="Override Timeframe Interval",
                    )

                gr.Markdown("02 · CHART OVERLAYS", elem_classes="section-label")
                overlay_checks = gr.CheckboxGroup(
                    choices=["EMA20", "EMA50"],
                    value=[],
                    label="Select EMA overlays to render on the chart",
                    info="Volume and RSI (14) are always displayed below the chart.",
                    elem_classes="overlay-checks",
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
            with gr.Column(scale=7, elem_id="sv-results-col"):
                sanity_output = gr.HTML("", elem_id="sanity-banner")

                with gr.Row(elem_classes="output-row", equal_height=True):
                    with gr.Column(scale=6):
                        signal_output = gr.Markdown(
                            "### PREDICTED SIGNAL: *Awaiting Analysis...*\n"
                            "Upload a chart screenshot or pick a ticker override to generate a 5-class signal and consensus check.",
                            elem_id="signal-zone",
                        )
                    with gr.Column(scale=4):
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

        submit_btn.click(
            fn=analyze_chart_pipeline,
            inputs=[image_input, override_ticker, override_tf, overlay_checks],
            outputs=[
                signal_output,
                metadata_output,
                forecast_chart,
                backtest_output,
                equity_chart,
                risk_output,
                sanity_output,
            ],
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
