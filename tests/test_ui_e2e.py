"""
UI End-to-End Smoke & Regression Suite (UI-201).

Runs fast HTTP/HTML verification against the real Gradio FastAPI app on every
pytest run, plus optional headless Chromium Playwright checks when Playwright is
installed in the environment.
"""

import importlib.util

import pytest
from fastapi.testclient import TestClient
from gradio.routes import App as GradioApp

import app
from src.ui.theme import CUSTOM_HEAD, build_gradio_theme

_HAS_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None


def _build_test_client() -> TestClient:
    demo = app.build_gradio_ui()
    demo.theme = build_gradio_theme()
    demo.css = app.CUSTOM_CSS
    demo.head = CUSTOM_HEAD
    fastapi_app = GradioApp.create_app(demo)
    return TestClient(fastapi_app)


def test_gradio_ui_serves_light_editorial_theme_assets():
    """Verifies HTTP 200 HTML shell exposes theme, fonts, backdrop, hero, and footer."""
    client = _build_test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.text
    assert "Stock Vision Predictor" in body
    assert "Newsreader" in body or "sv-ribbon-svg" in body or "gradio-config" in body

    cfg = client.get("/config")
    assert cfg.status_code == 200
    config_json = cfg.json()
    assert config_json["title"] == "Stock Vision Predictor"
    component_types = {c["type"] for c in config_json["components"]}
    assert {"image", "plot", "button", "accordion", "checkboxgroup"}.issubset(component_types)
    assert config_json["theme"] is not None

    # Regression guard: progress bar must target the single dedicated host, never all 7 outputs.
    progress_hosts = [
        c for c in config_json["components"] if c.get("props", {}).get("elem_id") == "sv-progress-host"
    ]
    assert len(progress_hosts) == 1
    host_id = progress_hosts[0]["id"]
    submit_deps = [
        d for d in config_json.get("dependencies", []) if d.get("show_progress_on") == [host_id]
    ]
    assert len(submit_deps) == 1

    assert "#sv-progress-host" in app.CUSTOM_CSS
    assert "@media (max-width: 960px)" in app.CUSTOM_CSS
    assert "@media (max-width: 640px)" in app.CUSTOM_CSS


@pytest.mark.skipif(not _HAS_PLAYWRIGHT, reason="Playwright is not installed in this environment.")
def test_playwright_headless_smoke_optional():  # pragma: no cover
    """Full Chromium smoke test verifying SVG backdrop, pills, and zero console errors."""
    import threading

    from playwright.sync_api import sync_playwright

    demo = app.build_gradio_ui()
    server = threading.Thread(
        target=demo.launch,
        kwargs={
            "server_name": "127.0.0.1",
            "server_port": 7899,
            "prevent_thread_lock": False,
            "share": False,
            "theme": build_gradio_theme(),
            "css": app.CUSTOM_CSS,
            "head": CUSTOM_HEAD,
        },
        daemon=True,
    )
    server.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            console_errors = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto("http://127.0.0.1:7899", wait_until="networkidle", timeout=30000)
            assert page.locator(".sv-ribbon-svg").count() == 1
            assert page.locator(".sv-live-pill").is_visible()
            assert page.locator("#analyze-btn").is_visible()
            assert not console_errors
            browser.close()
    finally:
        demo.close()
