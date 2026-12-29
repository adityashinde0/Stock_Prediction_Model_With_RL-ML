"""
Crisp single-line inline SVG icon helpers aligned to the botanical fintech palette.
All returned markup is free of emojis and safe for Gradio HTML/Markdown rendering.
"""

from __future__ import annotations

import html

_TONE_COLORS = {
    "ok": "#0f7b5b",
    "warn": "#a86c0e",
    "error": "#c83e4d",
    "info": "#1d6d76",
    "pine": "#102a23",
    "muted": "#5a736b",
    "neutral": "#34524a",
}

_ICON_PATHS = {
    "check-circle": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<path d="M8.5 12.2l2.3 2.3 4.7-4.8"/>'
    ),
    "alert-triangle": (
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    ),
    "x-circle": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<line x1="15" y1="9" x2="9" y2="15"/>'
        '<line x1="9" y1="9" x2="15" y2="15"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/>'
    ),
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="M9.2 12l2 2 3.8-4"/>'
    ),
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "chart-bar": (
        '<line x1="18" y1="20" x2="18" y2="10"/>'
        '<line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/>'
    ),
    "repeat": (
        '<polyline points="17 1 21 5 17 9"/>'
        '<path d="M3 11V9a4 4 0 0 1 4-4h14"/>'
        '<polyline points="7 23 3 19 7 15"/>'
        '<path d="M21 13v2a4 4 0 0 1-4 4H3"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="5"/>'
        '<circle cx="12" cy="12" r="1.5"/>'
    ),
    "dot": '<circle cx="12" cy="12" r="7.5" fill="currentColor" stroke="none"/>',
    "arrow-down-circle": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<polyline points="8 12 12 16 16 12"/>'
        '<line x1="12" y1="8" x2="12" y2="16"/>'
    ),
    "arrow-up-circle": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<polyline points="16 12 12 8 8 12"/>'
        '<line x1="12" y1="16" x2="12" y2="8"/>'
    ),
}


def svg_icon(name: str, tone: str = "neutral", size: int = 16) -> str:
    """
    Returns a single-line inline SVG icon safe for Gradio HTML and Markdown.

    All icon paths are authored in a 24x24 grid and explicitly scaled via
    <g transform="scale(...)"> into a 1:1 width/height coordinate space so
    rendering never clips even when a Markdown sanitizer strips/lowercases viewBox.
    """
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    color = _TONE_COLORS.get(tone, _TONE_COLORS["neutral"])
    safe_tone = html.escape(tone)
    safe_name = html.escape(name)
    scale = size / 24.0
    if name == "dot":
        group_attrs = f'transform="scale({scale:.4f})" fill="{color}" stroke="none"'
        svg_body = '<circle cx="12" cy="12" r="7.5"/>'
    else:
        group_attrs = (
            f'transform="scale({scale:.4f})" fill="none" stroke="{color}" '
            'stroke-width="2.15" stroke-linecap="round" stroke-linejoin="round"'
        )
        svg_body = body
    return (
        f'<svg class="sv-icon sv-icon-{safe_name} sv-tone-{safe_tone}" '
        f'width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'aria-hidden="true">'
        f"<g {group_attrs}>{svg_body}</g></svg>"
    )


def consensus_badge_html(status: str, label: str) -> str:
    """Renders a professional inline SVG consensus pill without emojis."""
    upper_status = str(status).upper()
    upper_label = str(label).upper()
    if upper_status == "ALIGNED" and "NEUTRAL" not in upper_label:
        tone = "ok"
        icon = svg_icon("check-circle", tone="ok", size=13)
    elif upper_status == "MIXED":
        tone = "warn"
        icon = svg_icon("alert-triangle", tone="warn", size=13)
    else:
        tone = "info"
        icon = svg_icon("info", tone="info", size=13)
    safe_label = html.escape(str(label))
    return f'<span class="sv-badge sv-badge-{tone}">{icon}{safe_label}</span>'
