"""
Institutional Plotly Charting & Signal-Aware Risk Level Helpers.
"""

import html
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.ui.icons import svg_icon

_INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}

CURRENCY_SYMBOLS: Dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "JPY": "¥",
    "CNY": "¥",
    "CNH": "¥",
    "EUR": "€",
    "GBP": "£",
    "HKD": "HK$",
    "CAD": "CA$",
    "AUD": "A$",
    "SGD": "S$",
    "CHF": "CHF ",
    "KRW": "₩",
    "TWD": "NT$",
    "GBp": "p",
}


def _price_decimals(price: float) -> int:
    """Returns 4 decimal places for sub-10 / FX prices, 2 decimals otherwise."""
    return 4 if abs(float(price)) < 10.0 else 2


def _currency_prefix_suffix(currency: str = "USD") -> tuple[str, str]:
    """Returns (prefix, suffix) strings for formatting prices and Plotly hovertemplates."""
    curr = str(currency or "USD").strip() or "USD"
    if curr == "GBp":
        return "", "p"
    sym = CURRENCY_SYMBOLS.get(curr) or CURRENCY_SYMBOLS.get(curr.upper())
    if sym:
        return sym, ""
    return f"{curr.upper()} ", ""


def _format_price(price: float, currency: str = "USD") -> str:
    """Formats a price with currency symbol and 4 decimals when < 10.00, 2 decimals otherwise."""
    val = float(price)
    decimals = _price_decimals(val)
    sign = "-" if val < 0 else ""
    abs_str = f"{abs(val):,.{decimals}f}"
    prefix, suffix = _currency_prefix_suffix(currency)
    return f"{sign}{prefix}{abs_str}{suffix}"


def calculate_risk_metrics(
    trajectory: Dict[str, Any],
    signal_label: str = "BUY",
) -> Dict[str, Any]:
    """
    Derives signal-aware risk management levels from the forecast trajectory:
      - LONG  (BUY / STRONG BUY)  : SL below entry (lower_bounds[:2]), TP above (max forecast).
      - SHORT (SELL / STRONG SELL): SL above entry (upper_bounds[:2]), TP below (min forecast).
      - HOLD  (NEUTRAL / HOLD)    : Watch bounds using forecast range; R:R marked N/A.
    """
    upper_bounds = trajectory.get("upper_bounds")
    lower_bounds = trajectory.get("lower_bounds")
    forecast_prices = trajectory.get("forecast_prices")
    if (
        upper_bounds is None
        or lower_bounds is None
        or forecast_prices is None
        or len(upper_bounds) == 0
        or len(lower_bounds) == 0
        or len(forecast_prices) == 0
    ):
        raise ValueError(
            "Trajectory must contain non-empty 'upper_bounds', 'lower_bounds', and 'forecast_prices'."
        )

    current_price = float(trajectory["last_observed_price"])
    upper_slice = [float(x) for x in upper_bounds[:2]]
    lower_slice = [float(x) for x in lower_bounds[:2]]
    forecast_vals = [float(x) for x in forecast_prices]

    upper_label = signal_label.upper()
    if "SELL" in upper_label:
        direction = "SHORT"
        raw_sl = sum(upper_slice) / len(upper_slice)
        raw_tp = min(forecast_vals)
        stop_loss = round(raw_sl, _price_decimals(raw_sl))
        take_profit = round(raw_tp, _price_decimals(raw_tp))
        risk = stop_loss - current_price
        reward = current_price - take_profit
        rr_ratio = round(reward / risk, 2) if risk > 0 and reward > 0 else float("nan")
    elif "BUY" in upper_label:
        direction = "LONG"
        raw_sl = sum(lower_slice) / len(lower_slice)
        raw_tp = max(forecast_vals)
        stop_loss = round(raw_sl, _price_decimals(raw_sl))
        take_profit = round(raw_tp, _price_decimals(raw_tp))
        risk = current_price - stop_loss
        reward = take_profit - current_price
        rr_ratio = round(reward / risk, 2) if risk > 0 and reward > 0 else float("nan")
    else:
        direction = "NEUTRAL"
        raw_sl = sum(lower_slice) / len(lower_slice)
        raw_tp = sum(upper_slice) / len(upper_slice)
        stop_loss = round(raw_sl, _price_decimals(raw_sl))
        take_profit = round(raw_tp, _price_decimals(raw_tp))
        rr_ratio = float("nan")

    return {
        "direction": direction,
        "current": current_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr_ratio": rr_ratio,
    }


def format_risk_card(
    metrics: Dict[str, Any],
    currency: Optional[str] = None,
) -> str:
    """Renders the signal-aware risk metrics as a clean Markdown card with inline SVG icons."""
    resolved_currency = str(currency or metrics.get("currency") or "USD").strip() or "USD"
    direction = metrics.get("direction", "LONG")
    rr_val = metrics["rr_ratio"]
    has_rr = isinstance(rr_val, (int, float)) and not np.isnan(rr_val)
    rr_display = f"{rr_val:.2f} : 1" if has_rr else "N/A"
    rr_icon = svg_icon("dot", tone="ok" if has_rr and rr_val >= 1.5 else "warn", size=12)
    shield_icon = svg_icon("shield", tone="pine", size=18)
    current_icon = svg_icon("target", tone="neutral", size=14)

    if direction == "SHORT":
        title = f"### {shield_icon}Risk Management Levels *(Short Setup)*"
        sl_label = f'{svg_icon("arrow-up-circle", tone="error", size=14)}**Stop-Loss (Above)**'
        tp_label = f'{svg_icon("arrow-down-circle", tone="ok", size=14)}**Take-Profit (Below)**'
    elif direction == "NEUTRAL":
        title = f"### {shield_icon}Risk Management Levels *(Neutral Watch Range)*"
        sl_label = f'{svg_icon("dot", tone="warn", size=12)}**Support Watch**'
        tp_label = f'{svg_icon("dot", tone="warn", size=12)}**Resistance Watch**'
    else:
        title = f"### {shield_icon}Risk Management Levels *(Long Setup)*"
        sl_label = f'{svg_icon("arrow-down-circle", tone="error", size=14)}**Stop-Loss (SL)**'
        tp_label = f'{svg_icon("arrow-up-circle", tone="ok", size=14)}**Take-Profit (TP)**'

    return (
        f"{title}\n"
        f"| Metric | Value |\n"
        f"|---|---|\n"
        f"| {current_icon}**Current Price** | `{_format_price(metrics['current'], currency=resolved_currency)}` |\n"
        f"| {sl_label} | `{_format_price(metrics['stop_loss'], currency=resolved_currency)}` |\n"
        f"| {tp_label} | `{_format_price(metrics['take_profit'], currency=resolved_currency)}` |\n"
        f"| {rr_icon}**Risk : Reward** | `{rr_display}` |"
    )


def _empty_chart_figure(title: str, height: Optional[int] = None) -> go.Figure:
    """Returns a cohesive light sage-ivory empty Plotly figure."""
    layout_kwargs: Dict[str, Any] = {
        "template": "plotly_white",
        "title": dict(
            text=html.escape(str(title)),
            font=dict(family="Newsreader, Georgia, serif", size=16, color="#34524a"),
            x=0.5,
            xanchor="center",
        ),
        "plot_bgcolor": "#fbfdfb",
        "paper_bgcolor": "#fbfdfb",
        "xaxis": dict(visible=False),
        "yaxis": dict(visible=False),
    }
    if height is not None:
        layout_kwargs["height"] = height
    return go.Figure().update_layout(**layout_kwargs)


def create_plotly_forecast_chart(
    ticker: str,
    timeframe: str,
    trajectory: Dict[str, Any],
    signal_label: str,
    processed_df: Optional[pd.DataFrame] = None,
    raw_df: Optional[pd.DataFrame] = None,
    overlay_choices: Optional[List[str]] = None,
    risk_metrics: Optional[Dict[str, Any]] = None,
    currency: Optional[str] = None,
) -> go.Figure:
    """
    Institutional 3-subplot Plotly chart:
      Row 1 (65%) — Candlestick OHLC history, probability fan forecast cone,
                    optional EMA20/EMA50 overlays, SL/TP/Current annotations.
      Row 2 (15%) — Volume bars (color-coded up/down candles).
      Row 3 (20%) — RSI (14) momentum oscillator with 70/30 reference bands.

    Because TechnicalIndicatorEngine preserves the DatetimeIndex, RSI and EMA
    overlays align accurately to exact timestamps even when fewer than 60 rows remain.
    """
    if overlay_choices is None:
        overlay_choices = []

    HISTORY_WINDOW = 60
    date_fmt = "%Y-%m-%d %H:%M" if timeframe in _INTRADAY_INTERVALS else "%Y-%m-%d"

    if "BUY" in signal_label:
        fc_line_color = "#0f8a65"
        fan_fill_color = "rgba(43, 212, 150, 0.20)"
    elif "SELL" in signal_label:
        fc_line_color = "#c83e4d"
        fan_fill_color = "rgba(200, 62, 77, 0.14)"
    else:
        fc_line_color = "#a86c0e"
        fan_fill_color = "rgba(196, 138, 28, 0.14)"

    ohlc_source = raw_df if raw_df is not None else processed_df
    has_ohlc = (
        ohlc_source is not None
        and not ohlc_source.empty
        and all(c in ohlc_source.columns for c in ["Open", "High", "Low", "Close"])
        and isinstance(ohlc_source.index, pd.DatetimeIndex)
    )

    if has_ohlc:
        ohlc_slice = ohlc_source.tail(HISTORY_WINDOW).sort_index(ascending=True)
        ohlc_dates = [pd.Timestamp(ts) for ts in ohlc_slice.index]
    else:
        ohlc_slice = None
        raw_hist_dates = trajectory.get("historical_dates")
        if raw_hist_dates is None or len(raw_hist_dates) == 0:
            ohlc_dates = []
        else:
            ohlc_dates = sorted(
                [pd.Timestamp(d) for d in pd.to_datetime(raw_hist_dates)]
            )

    raw_forecast_dates = trajectory.get("forecast_dates")
    if not ohlc_dates or raw_forecast_dates is None or len(raw_forecast_dates) == 0:
        return _empty_chart_figure(f"No chart data available for {ticker} ({timeframe.upper()})")

    last_hist_date = ohlc_dates[-1]

    f_df = (
        pd.DataFrame(
            {
                "date": [pd.Timestamp(d) for d in pd.to_datetime(raw_forecast_dates)],
                "price": trajectory["forecast_prices"],
                "upper": trajectory["upper_bounds"],
                "lower": trajectory["lower_bounds"],
            }
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    last_close = trajectory["last_observed_price"]
    resolved_currency = str(
        currency
        or trajectory.get("currency")
        or (raw_df.attrs.get("currency") if raw_df is not None else None)
        or (processed_df.attrs.get("currency") if processed_df is not None else None)
        or "USD"
    ).strip() or "USD"
    curr_prefix, curr_suffix = _currency_prefix_suffix(resolved_currency)
    price_fmt = ",.4f" if _price_decimals(last_close) == 4 else ",.2f"
    unc_scale = float(trajectory.get("uncertainty_scale", 1.5))
    cone_dates = [last_hist_date] + f_df["date"].tolist()
    cone_prices = [last_close] + f_df["price"].tolist()
    cone_upper = [last_close] + f_df["upper"].tolist()
    cone_lower = [last_close] + f_df["lower"].tolist()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.15, 0.20],
        vertical_spacing=0.03,
    )

    # ── Row 1: Candlestick OHLC ──────────────────────────────────────────
    if has_ohlc and ohlc_slice is not None:
        fig.add_trace(
            go.Candlestick(
                x=ohlc_dates,
                open=ohlc_slice["Open"].tolist(),
                high=ohlc_slice["High"].tolist(),
                low=ohlc_slice["Low"].tolist(),
                close=ohlc_slice["Close"].tolist(),
                name="OHLC",
                increasing=dict(line=dict(color="#118763", width=1.1), fillcolor="#1ca378"),
                decreasing=dict(line=dict(color="#b53342", width=1.1), fillcolor="#cf4856"),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    else:
        hist_prices = trajectory["historical_prices"]
        fig.add_trace(
            go.Scatter(
                x=ohlc_dates,
                y=hist_prices[-len(ohlc_dates) :],
                mode="lines",
                name="Historical Price",
                line=dict(color="#34524a", width=2),
            ),
            row=1,
            col=1,
        )

    # ── Row 1: Forecast Probability Fan ──────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=cone_dates,
            y=cone_lower,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cone_dates,
            y=cone_upper,
            mode="lines",
            name=f"Forecast Cone (±{unc_scale:.2f}σ)",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=fan_fill_color,
            hovertemplate=f"Upper: {curr_prefix}%{{y:{price_fmt}}}{curr_suffix}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cone_dates,
            y=cone_prices,
            mode="lines+markers",
            name="14-Period Forecast",
            line=dict(color=fc_line_color, width=2.2, dash="dot"),
            marker=dict(size=5, color=fc_line_color, symbol="circle"),
            hovertemplate=f"%{{x|{date_fmt}}}<br>Forecast: {curr_prefix}%{{y:{price_fmt}}}{curr_suffix}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ── Row 1: Optional EMA Overlays (using Close consistently) ──────────
    if ohlc_slice is not None and "Close" in ohlc_slice.columns:
        ema_source = ohlc_source.sort_index(ascending=True)["Close"]
        if "EMA20" in overlay_choices:
            ema20_series = ema_source.ewm(span=20, adjust=False).mean().tail(HISTORY_WINDOW)
            fig.add_trace(
                go.Scatter(
                    x=[pd.Timestamp(ts) for ts in ema20_series.index],
                    y=ema20_series.tolist(),
                    mode="lines",
                    name="EMA 20",
                    line=dict(color="#1e6f78", width=1.5),
                ),
                row=1,
                col=1,
            )
        if "EMA50" in overlay_choices:
            ema50_series = ema_source.ewm(span=50, adjust=False).mean().tail(HISTORY_WINDOW)
            fig.add_trace(
                go.Scatter(
                    x=[pd.Timestamp(ts) for ts in ema50_series.index],
                    y=ema50_series.tolist(),
                    mode="lines",
                    name="EMA 50",
                    line=dict(color="#b07d2b", width=1.5),
                ),
                row=1,
                col=1,
            )

    # ── Row 2: Volume Bars ───────────────────────────────────────────────
    if has_ohlc and ohlc_slice is not None and "Volume" in ohlc_slice.columns:
        vol_colors = [
            "rgba(28, 163, 120, 0.42)" if c >= o else "rgba(207, 72, 86, 0.40)"
            for o, c in zip(ohlc_slice["Open"], ohlc_slice["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=ohlc_dates,
                y=ohlc_slice["Volume"].fillna(0).tolist(),
                name="Volume",
                marker_color=vol_colors,
                showlegend=False,
                hovertemplate="Vol: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # ── Row 3: RSI (14) — Right-Aligned to Exact Timestamps ──────────────
    if processed_df is not None and not processed_df.empty and "RSI" in processed_df.columns:
        rsi_series = processed_df["RSI"].tail(HISTORY_WINDOW)
        if isinstance(processed_df.index, pd.DatetimeIndex):
            rsi_dates = [pd.Timestamp(ts) for ts in rsi_series.index]
        else:
            rsi_dates = ohlc_dates[-len(rsi_series) :]

        fig.add_trace(
            go.Scatter(
                x=rsi_dates,
                y=rsi_series.tolist(),
                mode="lines",
                name="RSI (14)",
                line=dict(color="#5a56a6", width=1.65),
                hovertemplate="RSI: %{y:.1f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(200, 62, 77, 0.06)", line_width=0, row=3, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor="rgba(15, 138, 101, 0.06)", line_width=0, row=3, col=1)
        for level, ref_label, ref_color in [
            (70, "OB 70", "rgba(200, 62, 77, 0.55)"),
            (30, "OS 30", "rgba(15, 138, 101, 0.55)"),
        ]:
            fig.add_hline(
                y=level,
                line_dash="dash",
                line_color=ref_color,
                line_width=1,
                annotation_text=ref_label,
                annotation_position="bottom right",
                annotation_font_size=9,
                row=3,
                col=1,
            )

    # ── Row 1: Annotated SL / TP / Current Price Lines ───────────────────
    if risk_metrics is not None:
        current_price = risk_metrics["current"]
        sl_price = risk_metrics["stop_loss"]
        tp_price = risk_metrics["take_profit"]
        direction = risk_metrics.get("direction", "LONG")
        tp_lbl = "Resistance" if direction == "NEUTRAL" else "TP"
        sl_lbl = "Support" if direction == "NEUTRAL" else "SL"

        price_annotations = [
            (
                current_price,
                "rgba(52, 82, 74, 0.72)",
                f"● {_format_price(current_price, currency=resolved_currency)}  Current",
            ),
            (
                tp_price,
                "rgba(15, 138, 101, 0.92)",
                f"▲ {_format_price(tp_price, currency=resolved_currency)}  {tp_lbl}",
            ),
            (
                sl_price,
                "rgba(200, 62, 77, 0.92)",
                f"▼ {_format_price(sl_price, currency=resolved_currency)}  {sl_lbl}",
            ),
        ]
        for price_level, ann_color, ann_text in price_annotations:
            fig.add_hline(
                y=price_level,
                line_dash="dash",
                line_color=ann_color,
                line_width=1.1,
                annotation_text=ann_text,
                annotation_position="top right",
                annotation_font_color=ann_color,
                annotation_font_size=11,
                row=1,
                col=1,
            )

    safe_ticker = html.escape(str(ticker))
    safe_timeframe = html.escape(str(timeframe).upper())
    safe_signal = html.escape(str(signal_label))

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{safe_ticker}  ·  {safe_timeframe}</b>"
                f"  <span style='color:{fc_line_color};font-size:12px;font-family:IBM Plex Mono,monospace;'>"
                f"▶ {safe_signal}</span>"
            ),
            x=0.015,
            y=0.96,
            xanchor="left",
            yanchor="top",
            pad=dict(t=4, b=6),
            font=dict(family="Newsreader, Georgia, serif", size=18, color="#102a23"),
        ),
        font=dict(family="IBM Plex Mono, monospace", color="#34524a"),
        template="plotly_white",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#fbfdfb", bordercolor="rgba(18,49,42,0.22)", font=dict(color="#102a23")),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=10, color="#34524a"),
            bgcolor="rgba(251,253,251,0)",
        ),
        margin=dict(l=12, r=108, t=88, b=24),
        plot_bgcolor="#fbfdfb",
        paper_bgcolor="#fbfdfb",
        xaxis_rangeslider_visible=False,
        height=560,
    )

    fig.update_yaxes(
        title_text=f"Price ({html.escape(resolved_currency)})",
        title_font=dict(size=10, color="#5a736b"),
        tickfont=dict(size=10, color="#34524a"),
        automargin=True,
        showgrid=True,
        gridcolor="rgba(18, 49, 42, 0.07)",
        zeroline=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Vol",
        title_font=dict(size=9, color="#5a736b"),
        tickfont=dict(size=8, color="#5a736b"),
        automargin=True,
        showgrid=False,
        zeroline=False,
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="RSI",
        title_font=dict(size=9, color="#5a736b"),
        tickfont=dict(size=9, color="#34524a"),
        automargin=True,
        range=[0, 100],
        showgrid=True,
        gridcolor="rgba(18, 49, 42, 0.07)",
        zeroline=False,
        dtick=20,
        row=3,
        col=1,
    )
    fig.update_xaxes(
        showgrid=False,
        tickfont=dict(size=9, color="#5a736b"),
        zeroline=False,
        row=3,
        col=1,
    )
    return fig


def create_equity_curve_chart(
    curve_df: pd.DataFrame,
    ticker: str = "",
    currency: str = "USD",
) -> go.Figure:
    """
    Renders a 2-subplot Out-of-Sample Equity Curve (Strategy vs Buy-and-Hold)
    and Underwater Drawdown (%) chart.
    """
    if curve_df is None or curve_df.empty:
        return _empty_chart_figure("No out-of-sample equity curve available")

    dates = [pd.Timestamp(ts) for ts in curve_df.index] if isinstance(curve_df.index, pd.DatetimeIndex) else list(range(len(curve_df)))
    resolved_currency = str(currency or "USD").strip() or "USD"
    curr_prefix, curr_suffix = _currency_prefix_suffix(resolved_currency)
    equity_unit = html.escape((curr_prefix or curr_suffix or resolved_currency).strip())

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.70, 0.30],
        vertical_spacing=0.05,
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=curve_df["Portfolio_Value"].tolist(),
            mode="lines",
            name="Strategy Equity",
            line=dict(color="#0f8a65", width=2.2),
            hovertemplate=f"Strategy: {curr_prefix}%{{y:,.2f}}{curr_suffix}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=curve_df["Benchmark_Value"].tolist(),
            mode="lines",
            name="Buy & Hold",
            line=dict(color="#6d847d", width=1.6, dash="dash"),
            hovertemplate=f"Benchmark: {curr_prefix}%{{y:,.2f}}{curr_suffix}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    drawdown = (
        curve_df["Drawdown_Pct"].tolist()
        if "Drawdown_Pct" in curve_df.columns
        else [0.0] * len(dates)
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=drawdown,
            mode="lines",
            name="Drawdown %",
            fill="tozeroy",
            fillcolor="rgba(200, 62, 77, 0.14)",
            line=dict(color="#c83e4d", width=1.35),
            hovertemplate="DD: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    safe_ticker = html.escape(str(ticker))
    title_prefix = f"{safe_ticker} · " if ticker else ""
    fig.update_layout(
        title=dict(
            text=f"<b>{title_prefix}Out-of-Sample Equity Curve & Drawdown</b>",
            x=0.02,
            y=0.95,
            xanchor="left",
            yanchor="top",
            pad=dict(t=4, b=6),
            font=dict(family="Newsreader, Georgia, serif", size=16, color="#102a23"),
        ),
        font=dict(family="IBM Plex Mono, monospace", color="#34524a"),
        template="plotly_white",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#fbfdfb", bordercolor="rgba(18,49,42,0.22)", font=dict(color="#102a23")),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=10),
        ),
        margin=dict(l=12, r=16, t=76, b=24),
        plot_bgcolor="#fbfdfb",
        paper_bgcolor="#fbfdfb",
        height=380,
    )
    fig.update_yaxes(title_text=f"Equity ({equity_unit})", automargin=True, showgrid=True, gridcolor="rgba(18, 49, 42, 0.07)", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", automargin=True, showgrid=True, gridcolor="rgba(18, 49, 42, 0.07)", row=2, col=1)
    return fig
