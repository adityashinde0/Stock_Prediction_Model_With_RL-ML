"""
Visual Theme, Animated Topographic Ribbon Backdrop, and Editorial HTML Helpers
for the Stock Vision Predictor Gradio Dashboard.
"""

from __future__ import annotations

import math
from typing import List

import gradio as gr
import plotly.graph_objects as go

# ── Palette Tokens (Sage Paper · Pine Ink · Mint Jade) ──────────────────────
PALETTE = {
    "bg": "#edf2ee",
    "bg_deep": "#e2ebe4",
    "surface": "#fbfdfb",
    "surface_tint": "#dfe8e1",
    "ink": "#102a23",
    "ink_secondary": "#38554d",
    "ink_muted": "#5a736b",
    "border": "rgba(18, 49, 42, 0.13)",
    "border_strong": "rgba(18, 49, 42, 0.24)",
    "jade": "#52f0b2",
    "jade_mid": "#2bd496",
    "jade_deep": "#0f7b5b",
    "crimson": "#c83e4d",
    "amber": "#b07414",
    "teal": "#1e6f78",
    "violet": "#5a56a6",
    "grid": "rgba(18, 49, 42, 0.08)",
}

CUSTOM_HEAD = """
<meta name="color-scheme" content="light" />
<meta name="theme-color" content="#edf2ee" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link
  href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap"
  rel="stylesheet"
/>
<script>
  (function () {
    function scrollProgressIntoView() {
      try {
        if (window.innerWidth > 960) return;
        var host = document.getElementById("sv-progress-host") || document.getElementById("sv-results-col");
        if (host) {
          setTimeout(function () {
            host.scrollIntoView({ behavior: "smooth", block: "start" });
          }, 120);
        }
      } catch (_) {}
    }

    function tunePlotlyForViewport() {
      try {
        if (!window.Plotly) return;
        var isMobile = window.innerWidth <= 640;
        var plots = document.querySelectorAll("#chart-container .js-plotly-plot");
        plots.forEach(function (el) {
          var layout = el.layout || {};
          var isForecast = layout.annotations && layout.annotations.some(function (a) {
            return a.text && (a.text.indexOf("Current") !== -1 || a.text.indexOf("TP") !== -1 || a.text.indexOf("SL") !== -1 || a.text.indexOf("Support") !== -1);
          });
          if (!isForecast) return;
          var targetR = isMobile ? 64 : 108;
          var targetH = isMobile ? 460 : 560;
          var targetT = isMobile ? 96 : 88;
          if (!layout.margin || layout.margin.r !== targetR || layout.height !== targetH) {
            window.Plotly.relayout(el, {
              "margin.l": isMobile ? 6 : 12,
              "margin.r": targetR,
              "margin.t": targetT,
              "height": targetH,
              "legend.font.size": isMobile ? 9 : 10
            });
          }
        });
      } catch (_) {}
    }

    document.addEventListener("click", function (ev) {
      var btn = ev.target && ev.target.closest ? ev.target.closest("#analyze-btn") : null;
      if (btn) scrollProgressIntoView();
    }, true);

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(tunePlotlyForViewport, 180);
    });

    if (typeof MutationObserver !== "undefined") {
      var mo = new MutationObserver(function (mutations) {
        var hasNewPlot = mutations.some(function (m) {
          if (!m.addedNodes || !m.addedNodes.length) return false;
          for (var i = 0; i < m.addedNodes.length; i++) {
            var n = m.addedNodes[i];
            if (n.nodeType === 1 && (n.classList.contains("js-plotly-plot") || (n.querySelector && n.querySelector(".js-plotly-plot")))) {
              return true;
            }
          }
          return false;
        });
        if (!hasNewPlot) return;
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(tunePlotlyForViewport, 150);
      });
      if (document.documentElement) {
        mo.observe(document.documentElement, { childList: true, subtree: true });
      }
    }
  })();
</script>
"""


def build_gradio_theme() -> gr.themes.Base:
    """
    Constructs a locked light sage-ivory Gradio theme so the dashboard renders
    consistently even when the user's browser or Space prefers dark mode.
    """
    sage_hue = gr.themes.Color(
        name="sage_jade",
        c50="#f4faf7",
        c100="#e2f5ec",
        c200="#c1ebd8",
        c300="#8ee0be",
        c400="#52f0b2",
        c500="#2bd496",
        c600="#179f71",
        c700="#107c59",
        c800="#0f5e45",
        c900="#0c4333",
        c950="#082a20",
    )
    pine_neutral = gr.themes.Color(
        name="pine_neutral",
        c50="#fbfdfb",
        c100="#edf2ee",
        c200="#dde6df",
        c300="#c4d3c9",
        c400="#91a89d",
        c500="#5a736b",
        c600="#38554d",
        c700="#25423a",
        c800="#18352d",
        c900="#102a23",
        c950="#0a1c17",
    )

    theme = gr.themes.Base(
        primary_hue=sage_hue,
        secondary_hue=sage_hue,
        neutral_hue=pine_neutral,
        font=[
            gr.themes.GoogleFont("Inter"),
            gr.themes.Font("system-ui"),
            gr.themes.Font("-apple-system"),
            gr.themes.Font("sans-serif"),
        ],
        font_mono=[
            gr.themes.GoogleFont("IBM Plex Mono"),
            gr.themes.Font("ui-monospace"),
            gr.themes.Font("monospace"),
        ],
    )

    # Lock both standard and *_dark slots to the refined light botanical palette.
    theme.set(
        body_background_fill="#edf2ee",
        body_background_fill_dark="#edf2ee",
        body_text_color="#102a23",
        body_text_color_dark="#102a23",
        body_text_color_subdued="#5a736b",
        body_text_color_subdued_dark="#5a736b",
        background_fill_primary="#fbfdfb",
        background_fill_primary_dark="#fbfdfb",
        background_fill_secondary="#f1f5f2",
        background_fill_secondary_dark="#f1f5f2",
        block_background_fill="#fbfdfb",
        block_background_fill_dark="#fbfdfb",
        block_border_color="rgba(18, 49, 42, 0.13)",
        block_border_color_dark="rgba(18, 49, 42, 0.13)",
        block_border_width="1px",
        block_label_background_fill="#e3ebe5",
        block_label_background_fill_dark="#e3ebe5",
        block_label_text_color="#38554d",
        block_label_text_color_dark="#38554d",
        block_title_text_color="#102a23",
        block_title_text_color_dark="#102a23",
        border_color_primary="rgba(18, 49, 42, 0.14)",
        border_color_primary_dark="rgba(18, 49, 42, 0.14)",
        border_color_accent="#2bd496",
        border_color_accent_dark="#2bd496",
        input_background_fill="#f7faf7",
        input_background_fill_dark="#f7faf7",
        input_border_color="rgba(18, 49, 42, 0.16)",
        input_border_color_dark="rgba(18, 49, 42, 0.16)",
        input_border_color_focus="#179f71",
        input_border_color_focus_dark="#179f71",
        input_placeholder_color="#738c84",
        input_placeholder_color_dark="#738c84",
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#ffffff",
        checkbox_background_color_selected="#52f0b2",
        checkbox_background_color_selected_dark="#52f0b2",
        checkbox_border_color="rgba(18, 49, 42, 0.24)",
        checkbox_border_color_dark="rgba(18, 49, 42, 0.24)",
        checkbox_border_color_selected="#179f71",
        checkbox_border_color_selected_dark="#179f71",
        checkbox_label_background_fill="#f2f6f3",
        checkbox_label_background_fill_dark="#f2f6f3",
        checkbox_label_background_fill_selected="#def8ec",
        checkbox_label_background_fill_selected_dark="#def8ec",
        checkbox_label_text_color="#38554d",
        checkbox_label_text_color_dark="#38554d",
        checkbox_label_text_color_selected="#0c4333",
        checkbox_label_text_color_selected_dark="#0c4333",
        button_primary_background_fill="linear-gradient(135deg, #5cf4b8 0%, #37dba0 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #5cf4b8 0%, #37dba0 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #74f8c4 0%, #43e5ab 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #74f8c4 0%, #43e5ab 100%)",
        button_primary_text_color="#0a251d",
        button_primary_text_color_dark="#0a251d",
        button_primary_border_color="#2bd496",
        button_primary_border_color_dark="#2bd496",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#ffffff",
        button_secondary_text_color="#102a23",
        button_secondary_text_color_dark="#102a23",
        button_secondary_border_color="rgba(18, 49, 42, 0.16)",
        button_secondary_border_color_dark="rgba(18, 49, 42, 0.16)",
        link_text_color="#0f7b5b",
        link_text_color_dark="#0f7b5b",
        table_even_background_fill="rgba(18, 49, 42, 0.02)",
        table_even_background_fill_dark="rgba(18, 49, 42, 0.02)",
        table_odd_background_fill="transparent",
        table_odd_background_fill_dark="transparent",
        color_accent_soft="rgba(82, 240, 178, 0.18)",
        panel_background_fill="#fbfdfb",
        panel_background_fill_dark="#fbfdfb",
    )
    return theme


def _generate_ribbon_paths(side: str, count: int = 24) -> List[str]:
    """
    Generates smooth parametric cubic-Bezier SVG path strings that fan outward
    from the left/right viewport edges and converge toward an airy center waist.
    """
    paths: List[str] = []
    width = 1600.0
    height = 900.0
    waist_y = 405.0

    for i in range(count):
        t = i / max(count - 1, 1)  # 0.0 .. 1.0
        # Edge distribution spans above and below the viewport slightly for lush framing
        y0 = -80.0 + t * (height + 160.0)
        # Subtle harmonic wave modulation for organic topographic silk feel
        wave_a = math.sin(t * math.pi * 2.1 + 0.4) * 58.0
        wave_b = math.cos(t * math.pi * 1.7 - 0.3) * 42.0
        # Pinch tightly at the focal waist
        y_end = waist_y + (t - 0.5) * 86.0
        stroke_opacity = round(0.16 + 0.36 * math.sin(t * math.pi), 3)
        stroke_width = 1.05 if i in (6, 12, 18) else 0.85

        if side == "left":
            x0, x_end = -20.0, 560.0
            c1x, c1y = 175.0 + wave_a * 0.45, y0 + wave_b * 0.9
            c2x, c2y = 365.0 - wave_b * 0.35, y_end + (y0 - waist_y) * 0.28 + wave_a * 0.4
            pulse_class = "sv-ribbon-line sv-ribbon-pulse-l" if i in (5, 11, 17) else "sv-ribbon-line"
        else:
            x0, x_end = width + 20.0, width - 560.0
            c1x, c1y = width - (175.0 - wave_a * 0.45), y0 - wave_b * 0.85
            c2x, c2y = width - (365.0 + wave_b * 0.35), y_end + (y0 - waist_y) * 0.28 - wave_a * 0.35
            pulse_class = "sv-ribbon-line sv-ribbon-pulse-r" if i in (6, 12, 18) else "sv-ribbon-line"

        d = f"M {x0:.1f},{y0:.1f} C {c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {x_end:.1f},{y_end:.1f}"
        paths.append(
            f'<path class="{pulse_class}" d="{d}" '
            f'stroke="url(#sv-ribbon-grad-{side})" '
            f'stroke-width="{stroke_width}" '
            f'stroke-opacity="{stroke_opacity}" fill="none" />'
        )
    return paths


def build_wave_backdrop_html() -> str:
    """Returns a fixed, pointer-events-none animated SVG topographic ribbon backdrop."""
    left_paths = "\n      ".join(_generate_ribbon_paths("left", count=26))
    right_paths = "\n      ".join(_generate_ribbon_paths("right", count=26))
    return f"""
<div class="sv-backdrop" aria-hidden="true">
  <div class="sv-ambient-orb sv-orb-1"></div>
  <div class="sv-ambient-orb sv-orb-2"></div>
  <svg class="sv-ribbon-svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
    <defs>
      <linearGradient id="sv-ribbon-grad-left" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#3c8d73" stop-opacity="0.72" />
        <stop offset="55%" stop-color="#5aa68c" stop-opacity="0.88" />
        <stop offset="100%" stop-color="#38d99a" stop-opacity="0.18" />
      </linearGradient>
      <linearGradient id="sv-ribbon-grad-right" x1="100%" y1="0%" x2="0%" y2="0%">
        <stop offset="0%" stop-color="#3c8d73" stop-opacity="0.72" />
        <stop offset="55%" stop-color="#5aa68c" stop-opacity="0.88" />
        <stop offset="100%" stop-color="#38d99a" stop-opacity="0.18" />
      </linearGradient>
    </defs>
    <g class="sv-wing sv-wing-left">
      {left_paths}
    </g>
    <g class="sv-wing sv-wing-right">
      {right_paths}
    </g>
  </svg>
</div>
"""


def build_topbar_and_hero_html() -> str:
    """Builds the floating pill navigation bar and compact editorial hero."""
    return """
<div class="sv-header-shell">
  <nav class="sv-pill-nav" aria-label="Application header">
    <div class="sv-brand">
      <span class="sv-brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="16" height="16" fill="none">
          <rect x="4.5" y="10" width="3" height="8" rx="1" fill="#5cf4b8"/>
          <line x1="6" y1="6.5" x2="6" y2="19.5" stroke="#5cf4b8" stroke-width="1.3" stroke-linecap="round"/>
          <rect x="10.5" y="6.5" width="3" height="7" rx="1" fill="#e9f6f0"/>
          <line x1="12" y1="4" x2="12" y2="16.5" stroke="#e9f6f0" stroke-width="1.3" stroke-linecap="round"/>
          <path d="M16 14.5 C17.5 11.5, 19 8.5, 20.5 6" stroke="#5cf4b8" stroke-width="1.7" stroke-linecap="round"/>
          <circle cx="20.5" cy="6" r="1.6" fill="#5cf4b8"/>
        </svg>
      </span>
      <span class="sv-brand-name">Stock Vision</span>
    </div>

    <div class="sv-nav-tags">
      <span class="sv-nav-pill">OCR · VISION</span>
      <span class="sv-nav-pill">BiLSTM · MC-DROPOUT</span>
      <span class="sv-nav-pill">v2_STATIONARY</span>
    </div>

    <div class="sv-live-pill">
      <span class="sv-pulse-dot" aria-hidden="true"></span>
      <span>LIVE TERMINAL</span>
    </div>
  </nav>

  <header class="sv-hero">
    <p class="sv-eyebrow">MULTI-MODAL QUANTITATIVE ASSISTANT</p>
    <h1 class="sv-hero-title">
      Stock Vision Predictor <span class="sv-hero-italic">— calibrated chart intelligence.</span>
    </h1>
    <p class="sv-hero-sub">
      Upload a TradingView screenshot or choose any yfinance ticker. Extract metadata via OCR,
      classify <strong>5-class trading signals</strong>, project a <strong>14-period conformal trajectory</strong>,
      and inspect honest out-of-sample performance.
    </p>
  </header>
</div>
"""


def build_footer_html() -> str:
    """Minimal institutional colophon footer."""
    return """
<footer class="sv-footer">
  <span class="sv-footer-left">Created by <strong>aDi</strong> · Stock Vision Predictor</span>
  <span class="sv-footer-sep">·</span>
  <span class="sv-footer-right">Educational &amp; research use only — not financial advice.</span>
</footer>
"""


def create_awaiting_forecast_figure() -> go.Figure:
    """
    Cohesive light-sage empty-state Plotly figure rendered before the first analysis
    so the terminal canvas feels intentional and luminous instead of a blank box.
    """
    xs = [i for i in range(40)]
    upper = [100 + 2.4 * math.sin(i * 0.22) + (i * 0.19) for i in xs]
    mid = [100 + 1.9 * math.sin(i * 0.22) + (i * 0.09) for i in xs]
    lower = [100 + 1.4 * math.sin(i * 0.22) - (i * 0.05) for i in xs]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=lower,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=upper,
            mode="lines",
            line=dict(color="rgba(43, 212, 150, 0.22)", width=1),
            fill="tonexty",
            fillcolor="rgba(82, 240, 178, 0.11)",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=mid,
            mode="lines",
            line=dict(color="rgba(16, 42, 35, 0.20)", width=1.6, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_annotation(
        x=0.5,
        y=0.56,
        xref="paper",
        yref="paper",
        text="<b>Awaiting Chart Analysis</b>",
        showarrow=False,
        font=dict(family="Newsreader, Georgia, serif", size=22, color="#102a23"),
    )
    fig.add_annotation(
        x=0.5,
        y=0.42,
        xref="paper",
        yref="paper",
        text="UPLOAD A CHART SCREENSHOT OR SET AN OVERRIDE<br>TO RENDER THE 14-PERIOD FORECAST",
        showarrow=False,
        align="center",
        font=dict(family="IBM Plex Mono, monospace", size=10, color="#5a736b"),
    )

    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=16, r=16, t=22, b=16),
        plot_bgcolor="#fbfdfb",
        paper_bgcolor="#fbfdfb",
        showlegend=False,
        xaxis=dict(visible=False, range=[0, 39]),
        yaxis=dict(visible=False, range=[92, 114]),
    )
    return fig
