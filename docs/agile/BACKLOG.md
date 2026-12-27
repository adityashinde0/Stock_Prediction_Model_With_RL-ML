# Stock Vision Predictor — Prioritized Agile Product Backlog

**Methodology:** RICE / WSJF hybrid scoring across the 6 BMAD-audited areas  
**Scoring Formula:** $\text{WSJF} = \frac{\text{Business Value (1–10)} + \text{Risk Reduction (1–10)} + \text{Time Criticality (1–10)}}{\text{Effort / Story Points (1, 2, 3, 5, 8)}}$

## Definition of Done (DoD)
A backlog story is **Done** only when:
1. Implementation satisfies all Acceptance Criteria without violating compatibility invariants (`v1_raw` / `v2_stationary`, saved `models/` checkpoints + `.sha256` sidecars, public signatures, offline `tmp_path` test isolation).
2. Unit and integration tests cover both happy paths and failure/edge cases.
3. `ruff check src/ tests/ scripts/ app.py` passes with exit code `0`.
4. `pytest --cov=src --cov-report=term-missing --cov-fail-under=85` passes with exit code `0` and all tests green.
5. Documentation (`README.md`, `CHANGELOG.md`, docstrings) reflects the implemented behavior accurately.

---

## Epic 1 — Core ML, Checkpoint Integrity & Backtesting (`src/models/`, `src/backtester/`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **ML-101** | **Shared SHA-256 Integrity Module** — *As a security maintainer, I want a single shared `_integrity.py` module so checkpoint hashing/verification cannot drift between `SignalClassifier` and `PriceTrajectoryForecaster`.* | **13.0** (26/2) | 2 | **Sprint 1** | M2 |
| **ML-102** | **Purge Multi-Step Horizon Leakage & Decouple Conformal Calibration** — *As a quant researcher, I want `PriceTrajectoryForecaster` to enforce a `forecast_horizon` purge gap before validation splits and separate early-stopping validation from conformal calibration so interval widths are unbiased.* | **9.3** (28/3) | 3 | **Sprint 1** | M2 |
| **ML-103** | **Chronological Sorting, Finite Feature Validation & RF Thread Control** — *As an ML engineer, I want training, walk-forward CV, and inference paths to sort `DatetimeIndex`, reject NaN/Inf/missing features, and set `RandomForestClassifier(n_jobs=1)` so concurrent requests never corrupt predictions or oversubscribe CPUs.* | **8.0** (24/3) | 3 | **Sprint 1** | M2 |
| **ML-104** | **Backtester Guards & Open-Position Reporting** — *As a strategy evaluator, I want `StrategyBacktester` to validate `initial_capital > 0` and `fee >= 0`, `WalkForwardValidator` to validate `forward_periods >= 1`, and metrics to report `open_position` + `unrealized_trade_return_pct` when ending in a Long position.* | **9.5** (19/2) | 2 | **Sprint 1** | M2 |
| **ML-201** | **Reinforcement Learning (RL) Trading Agent Design & Offline Prototype** — *As a researcher, I want a Gym-compatible trading environment and offline RL policy trainer (e.g., PPO/DQN with transaction fees and Sharpe/Sortino reward shaping) benchmarked against `SignalClassifier` on `WalkForwardValidator`, fulfilling the `RL-ML` roadmap transparently.* | **2.5** (20/8) | 8 | **Sprint 2+** | Backlog |
| **ML-202** | **Multi-Asset `v2_stationary` Pretraining & Conformal Re-Calibration** — *As a user analyzing equities/FX/crypto, I want default checkpoints trained across a balanced multi-asset `v2_stationary` corpus rather than single-asset `BTC-USD` (`oos_accuracy: 0.283`, `conformal_scale: 5.8575`).* | **4.0** (20/5) | 5 | **Sprint 2+** | Backlog |

### Sprint 1 Acceptance Criteria (Epic 1)
- **ML-101:** `src/models/_integrity.py` owns `sha256_sidecar_path`, `write_sha256_sidecar`, `verify_sha256_sidecar`; `forecaster.py` and `signal_classifier.py` import it with zero duplicate regex/digest code; tampered or malformed sidecars return `False` and missing sidecars warn-and-allow.
- **ML-102:** `_train_dl_model()` and `_train_sklearn_fallback()` apply `safe_train_end = split_row - forecast_horizon` (when rows allow), fit `StandardScaler` strictly on `X_raw[:safe_train_end]`, start `val_start` with zero target overlap with `y_train`, and split `X_val` for conformal calibration when `len(X_val) >= 10`.
- **ML-103:** Unsorted `DatetimeIndex` inputs are sorted ascending before splits in `SignalClassifier.train()`, `PriceTrajectoryForecaster._train_dl_model()` / `_train_sklearn_fallback()`, and `WalkForwardValidator.run()`. Missing columns or `NaN`/`±Inf` in train/inference features raise `ValueError`. `RandomForestClassifier` uses `n_jobs=1`.
- **ML-104:** `StrategyBacktester` raises `ValueError` on `initial_capital <= 0` or `fee < 0`, `WalkForwardValidator` raises `ValueError` on `forward_periods < 1`, and `run_backtest()` includes `open_position` (`bool`) and `unrealized_trade_return_pct` (`Optional[float]`) while keeping `total_trades` strictly for closed trades.

---

## Epic 2 — Data Fetcher & Technical Indicators (`src/data/`, `src/config.py`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **DATA-101** | **Thread-Safe Bounded Cache & Ticker/Column Validation** — *As an operations engineer, I want `MarketDataFetcher` to guard `_DATA_CACHE` with `threading.RLock()` and a `128`-entry cap, normalize `interval` casing in `resolve_period()`, strip/reject multi-ticker strings, and reject duplicate columns.* | **11.5** (23/2) | 2 | **Sprint 1** | M3 |
| **DATA-102** | **OHLC Validation & Chronological Sort in `TechnicalIndicatorEngine`** — *As a pipeline engineer, I want `add_all_indicators()` to validate `High`/`Low`/`Close` upfront and sort unsorted `DatetimeIndex` frames before computing rolling/EMA features.* | **18.0** (18/1) | 1 | **Sprint 1** | M3 |
| **DATA-201** | **Interval-Aware Lookback & Adaptive EMA Warm-up for `"1wk"`/`"1mo"`** — *As a swing/position trader, I want `app.py` and `TechnicalIndicatorEngine` to request longer lookbacks (`"10y"`/`"max"`) or adapt EMA200 warm-up for `"1wk"` and `"1mo"` so weekly/monthly charts do not fail the `200`-bar threshold under `period="2y"`.* | **3.6** (18/5) | 5 | **Sprint 2+** | Backlog |

### Sprint 1 Acceptance Criteria (Epic 2)
- **DATA-101:** `_DATA_CACHE` uses `threading.RLock()` and evicts expired/oldest entries above `MAX_CACHE_ENTRIES = 128`; `resolve_period("5y", "1H")` resolves `"730d"`; `"BTC-USD ETH-USD"` or empty ticker returns empty `DataFrame` without calling `yf.download`; duplicate level-0 columns after MultiIndex flattening return empty (or fallback if `allow_fallback=True`); optional `max_retries: int = 0` preserves single-call mock tests.
- **DATA-102:** Missing `High`/`Low`/`Close` returns empty `DataFrame` cleanly with a warning; unsorted `DatetimeIndex` rows are sorted chronologically before EMA/rolling feature computation; `v2_stationary` scale-invariance tests remain green.

---

## Epic 3 — Vision OCR Pipeline & Evaluation (`src/vision/ocr_engine.py`, `scripts/eval_ocr.py`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **OCR-101** | **Disambiguate Volume Tokens from `"1M"` Timeframe** — *As a chart user, I want `"Vol 1M"` or `"51.08M"` in a chart header to be stripped before matching `"1M"` so daily charts aren't misclassified as monthly (`"1mo"`).* | **25.0** (25/1) | 1 | **Sprint 1** | M3 |
| **OCR-102** | **`=F` Suffix Stripping, `C:`/`C=` Price Parsing, & Image Bounds** — *As a vision maintainer, I want `parse_ticker` to strip `"=F"`, `parse_price` to accept `C:`/`C=`, and `preprocess_image` to enforce `MAX_IMAGE_BYTES = 25 MiB` and normalize float/uint16 arrays.* | **16.0** (16/1) | 1 | **Sprint 1** | M3 |
| **OCR-103** | **Rich OCR Evaluation Metrics & `--min-accuracy` Gate** — *As a QA engineer, I want `scripts/eval_ocr.py` to report `fallback_count`, `ticker_accuracy_pct`, `timeframe_accuracy_pct`, `price_within_1pct`, and `mean_price_error_pct`, and fail with exit code `1` when below `--min-accuracy`.* | **15.0** (15/1) | 1 | **Sprint 1** | M3 |

### Sprint 1 Acceptance Criteria (Epic 3)
- **OCR-101:** `parse_timeframe(["AAPL", "1D", "Vol 1M", "C218.11"])` returns `("1d", ...)`, while `parse_timeframe(["AAPL", "1M", "210.50"])` still returns `("1mo", ...)`.
- **OCR-102:** `GC=F` / `CL=F` strip cleanly in fallback loop; `C:218.11` and `C=218.11` parse to `218.11`; files > 25 MiB raise `ValueError`; float `[0..1]` and `uint16` numpy images convert safely to `uint8`.
- **OCR-103:** `evaluate_charts()` returns all 5 new summary keys; `eval_ocr.py --min-accuracy 80` exits `1` when `accuracy_pct < 80.0`.

---

## Epic 4 — Gradio App Security, Concurrency & UX (`app.py`, `src/ui/charts.py`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **UI-101** | **HTML Escaping (XSS Prevention), Thread Locks, Request-Local Cold-Start & Fail-Closed Integrity** — *As a deployment owner, I want user/OCR strings escaped in HTML/Plotly titles, `_ocr_engine` and model loading locked, cold-start training isolated per request, and corrupt `.sha256` checkpoints to fail closed.* | **13.5** (27/2) | 2 | **Sprint 1** | M4 |
| **UI-102** | **Error Figure Consistency, `live_price > 0` Guard & Dead Metric Cleanup** — *As a frontend maintainer, I want `raw_df.empty` to return a cohesive empty chart + error banner, guard `live_price <= 0`, and remove unused `forecast_eval` calculations.* | **14.0** (14/1) | 1 | **Sprint 1** | M4 |
| **UI-201** | **Live Browser Playwright E2E Smoke Suite** — *As a QA engineer, I want automated Playwright tests verifying Light Sage-Ivory theme rendering, Upload/Override controls, and Plotly canvas interactions in headless Chromium.* | **3.0** (15/5) | 5 | **Sprint 2+** | Backlog |

### Sprint 1 Acceptance Criteria (Epic 4)
- **UI-101:** Malicious ticker strings (e.g., `<script>alert(1)</script>`) are escaped via `html.escape()` in `_format_banner()` and Plotly chart titles; `_ocr_lock` and `_model_lock` guard shared singletons; missing on-disk checkpoints use request-local instances without mutating `app.classifier` / `app.forecaster`; corrupted on-disk checkpoints return `### ❌ CHECKPOINT INTEGRITY ERROR` without falling back to cold-start training.
- **UI-102:** `live_price <= 0` does not raise `ZeroDivisionError`; `raw_df.empty` populates `sanity_banner` and uses `_empty_chart_figure`; `_compute_oos_metrics` retains its 4-tuple contract or cleans up dead computation without breaking callers.

---

## Epic 5 — Testing, CI/CD, Packaging & Docker (`.github/workflows/ci.yml`, `pyproject.toml`, `requirements.txt`, `Dockerfile`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **OPS-101** | **Align `gradio>=6.0.0` & `pyproject.toml` Runtime Dependencies** — *As a contributor, I want `requirements.txt` and `pyproject.toml` to declare `gradio>=6.0.0` and runtime `[project] dependencies` so `pip install .` matches `app.py`'s Gradio 6 launch API.* | **22.0** (22/1) | 1 | **Sprint 1** | M4 |
| **OPS-102** | **Harden CI Workflow & `Dockerfile`** — *As a DevOps engineer, I want `.github/workflows/ci.yml` to enforce least-privilege permissions, concurrency cancellation, timeouts, import smoke checks, and `--cov-fail-under=85`, and `Dockerfile` to drop `build-essential` and set `EASYOCR_MODULE_PATH=/app/.easyocr`.* | **11.0** (22/2) | 2 | **Sprint 1** | M4 |

### Sprint 1 Acceptance Criteria (Epic 5)
- **OPS-101:** `requirements.txt` requires `gradio>=6.0.0`; `pyproject.toml` lists runtime dependencies under `[project] dependencies`.
- **OPS-102:** `ci.yml` includes `permissions: contents: read`, `concurrency`, `timeout-minutes: 20`, `python -c "import app; from scripts import train, eval_ocr"`, and `pytest --cov=src --cov-report=term-missing --cov-fail-under=85`. `Dockerfile` sets `EASYOCR_MODULE_PATH=/app/.easyocr`, creates `/app/.easyocr` owned by `appuser`, and omits `build-essential`.

---

## Epic 6 — Documentation & BMAD/Agile Alignment (`docs/`, `README.md`, `CHANGELOG.md`)

| Story ID | Title & User Story | WSJF | Pts | Sprint | Milestone |
|---|---|---|---|---|---|
| **DOC-101** | **Author BMAD Impact Audit, Architecture/PRD, Backlog & Sprint Plan** — *As an engineering lead, I want durable BMAD and Agile planning artifacts covering all 6 project areas with verified `file:line` citations.* | **10.5** (21/2) | 2 | **Sprint 1** | M1 |
| **DOC-102** | **Align `README.md`, `CHANGELOG.md`, and Docstrings with Implemented v0.3.1 System** — *As a new contributor, I want `README.md`, `CHANGELOG.md`, and `indicators.py` docstrings to accurately reflect Gradio 6+, `v2_stationary` (20) + `v1_raw` (21) across 28 engineered columns, the Light Sage-Ivory Botanical theme, `.sha256` sidecars, `--schema`/`--folds` CLI flags, and unimplemented RL status.* | **18.0** (18/1) | 1 | **Sprint 1** | M1 & M3 |
