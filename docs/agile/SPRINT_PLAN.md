# Stock Vision Predictor — Sprint 1 & Roadmap Plan

**Release Target:** `v0.3.1` (Sprint 1 Production Hardening)  
**Baseline:** `v0.3.0` (`55 passed`, `90%` coverage on `src/`)

---

## 1. Sprint 1 Goal
Eliminate data leakage, concurrency races, XSS surfaces, and configuration/documentation drift across the active supervised ML + BiLSTM + OCR + Gradio 6+ pipeline while preserving all existing checkpoint, schema (`v1_raw` / `v2_stationary`), and offline test isolation contracts.

---

## 2. Sprint 1 Milestone Breakdown (Disjoint File Ownership)

| Milestone | Scope & Stories | Strictly Owned Files | Target Verification |
|---|---|---|---|
| **M1 — BMAD/Agile Planning & Docs Alignment** | `DOC-101`, `DOC-102` (BMAD audit, PRD/Architecture, Backlog, Sprint Plan, `README.md`, `CHANGELOG.md`) | `docs/bmad/IMPACT_AUDIT.md`, `docs/bmad/ARCHITECTURE_AND_PRD.md`, `docs/agile/BACKLOG.md`, `docs/agile/SPRINT_PLAN.md`, `README.md`, `CHANGELOG.md` | All 4 docs present; Markdown links & repo symbols verified |
| **M2 — Core ML, Integrity & Backtesting Hardening** | `ML-101`, `ML-102`, `ML-103`, `ML-104` (shared `_integrity.py`, purge gaps & decoupled conformal calibration, sort + finiteness checks, `n_jobs=1`, backtester guards & open-position fields) | `src/models/_integrity.py` (new), `src/models/forecaster.py`, `src/models/signal_classifier.py`, `src/backtester/metrics.py`, `src/backtester/walk_forward.py`, `tests/test_models_inference.py`, `tests/test_backtester.py`, `tests/test_consensus_walk_forward.py` | `ruff check` + `pytest tests/test_models_inference.py tests/test_backtester.py tests/test_consensus_walk_forward.py` |
| **M3 — Fetcher, Indicators, OCR & Eval Hardening** | `DATA-101`, `DATA-102`, `OCR-101`, `OCR-102`, `OCR-103`, `DOC-102` (bounded locked `_DATA_CACHE`, ticker/col validation, indicator OHLC/sort checks & docstrings, `"Vol 1M"` fix, `=F` strip, `C:`/`C=`, image size/dtype bounds, `eval_ocr.py --min-accuracy`) | `src/config.py`, `src/data/fetcher.py`, `src/data/indicators.py`, `src/vision/ocr_engine.py`, `scripts/eval_ocr.py`, `tests/test_fetcher.py`, `tests/test_data_indicators.py`, `tests/test_vision_ocr.py` | `ruff check` + `pytest tests/test_fetcher.py tests/test_data_indicators.py tests/test_vision_ocr.py` + `python scripts/eval_ocr.py --cpu --no-download` |
| **M4 — App/UI Security, CI/CD, Packaging & Docker** | `UI-101`, `UI-102`, `OPS-101`, `OPS-102` (HTML escaping, `_ocr_lock`/`_model_lock`, request-local cold-start, fail-closed integrity error, `live_price > 0` guard, `gradio>=6.0.0`, `pyproject.toml` deps, `ci.yml` hardening, `Dockerfile` EasyOCR path) | `app.py`, `src/ui/charts.py`, `.github/workflows/ci.yml`, `pyproject.toml`, `requirements.txt`, `Dockerfile`, `tests/test_app_ui.py` | `ruff check` + `pytest --cov=src --cov-report=term-missing --cov-fail-under=85` + import smoke test |

---

## 3. Canonical Verification Commands

Run after all milestones merge:

```bash
# 1. Static analysis
ruff check src/ tests/ scripts/ app.py

# 2. Full offline test suite with >=85% coverage gate
pytest --cov=src --cov-report=term-missing --cov-fail-under=85

# 3. Module import smoke check
python -c "import app; from scripts import train, eval_ocr"

# 4. OCR evaluation harness (local cached weights / offline JSON verification)
python scripts/eval_ocr.py --cpu --no-download

# 5. Saved checkpoint SHA-256 integrity verification
python -c "from src.models.signal_classifier import SignalClassifier; from src.models.forecaster import PriceTrajectoryForecaster; assert SignalClassifier().load_model() and PriceTrajectoryForecaster().load_model()"
```

---

## 4. Sprint 2+ Roadmap

| Priority | Backlog ID | Initiative | Key Deliverable |
|---|---|---|---|
| **P1** | `DATA-201` | **Adaptive Lookback & EMA Warm-up for `"1wk"` / `"1mo"`** | Interval-aware `period` selection (`"10y"` / `"max"`) in `app.py` / `scripts/train.py` and configurable EMA trend span so `"1wk"` and `"1mo"` charts pass `MIN_ROWS_REQUIRED` and `"1mo"` can be enabled in `SUPPORTED_TIMEFRAMES`. |
| **P2** | `ML-202` | **Multi-Asset `v2_stationary` Pretraining & Conformal Re-Calibration** | Train shared `v2_stationary` checkpoints across equities, crypto, and FX with purged + decoupled conformal validation (`conformal_scale` benchmarked away from `5.8575` ceiling). |
| **P3** | `ML-201` | **Reinforcement Learning (RL) Trading Policy Agent** | Gymnasium-compatible OHLCV + fee environment, offline PPO/DQN trainer, and side-by-side `WalkForwardValidator` benchmark vs. `SignalClassifier` (`RL-ML` integration). |
| **P4** | `UI-201` | **Playwright Headless UI Regression Suite** | Automated browser smoke tests asserting Light Sage-Ivory theme tokens, chart rendering, and upload/override workflows. |

---

## 5. Release Readiness Checklist (`v0.3.1`)

- [ ] `ruff check src/ tests/ scripts/ app.py` exits `0`
- [ ] `pytest --cov=src --cov-report=term-missing --cov-fail-under=85` exits `0`
- [ ] `python -c "import app; from scripts import train, eval_ocr"` exits `0`
- [ ] `models/signal_classifier.pkl` + `.sha256` and `models/dl_forecaster.pth` + `.sha256` pass `load_model()` verification untouched
- [ ] `docs/bmad/IMPACT_AUDIT.md`, `docs/bmad/ARCHITECTURE_AND_PRD.md`, `docs/agile/BACKLOG.md`, and `docs/agile/SPRINT_PLAN.md` complete and linked from `README.md`
- [ ] `README.md` and `CHANGELOG.md` updated (`Gradio 6+`, `v2_stationary` 20 + `v1_raw` 21 across 28 engineered columns, Light Sage-Ivory Botanical Editorial Theme, CLI flags, RL status note, educational/research disclaimer)
