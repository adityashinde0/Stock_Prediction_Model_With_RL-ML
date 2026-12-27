# Stock Vision Predictor — BMAD Impact Audit

**Audit Date:** 2026-12-27  
**Target Version:** `v0.3.0` → `v0.3.1` (Sprint 1 Production Hardening)  
**Methodology:** BMAD (**Business · Mission · Architecture · Delivery**) across all 6 project areas  
**Baseline Verification (Pre-Hardening):**
- `ruff check src/ tests/ scripts/ app.py` → Exit `0` (`All checks passed!`)
- `pytest --cov=src --cov-report=term-missing` → Exit `0` (`55 passed`, `90%` coverage across `src/`, 1548 statements / 151 missed)
- On-disk artifacts: `models/dl_forecaster.pth` (`v2_stationary`, `horizon=14`, `n_features=20`, `.sha256` verified), `models/signal_classifier.pkl` (`v2_stationary`, `random_forest`, `.sha256` verified), `models/training_metrics.json`.

---

## 1. BMAD Executive Summary

| BMAD Dimension | Current Baseline Assessment | Key Risks Identified | Sprint 1 Remediation Focus |
|---|---|---|---|
| **Business** | Open-source educational/research multi-modal chart analysis app deployed on Gradio 6 / Hugging Face Spaces (`README.md:1-25`). Title references `RL-ML`, while RL is unimplemented (`README.md:1, 45`). | Multi-user web concurrency races (`app.py:69-78`), unescaped HTML interpolation (`app.py:101-107`, `src/ui/charts.py:424`), and inflated conformal intervals (`conformal_scale: 5.8575` in `models/training_metrics.json:27`) erode trust and reliability. | Lock down web security (HTML escaping, thread locks, fail-closed integrity), preserve educational disclaimer, and make RL scope transparent. |
| **Mission** | End-to-end pipeline: TradingView OCR → `yfinance` ingestion → 28 engineered indicators (`v2_stationary` 20 / `v1_raw` 21) → 5-class `SignalClassifier` + BiLSTM `PriceTrajectoryForecaster` → `evaluate_consensus` → OOS `StrategyBacktester`. | Multi-step horizon target leakage (`src/models/forecaster.py:276-290`), missing chronological sort & finiteness validation, `"Vol 1M"` → `"1mo"` OCR collision (`src/vision/ocr_engine.py:229-243`), and `"1wk"`/`"1mo"` EMA200 data starvation (`app.py:253`). | Purge forecast horizon gaps, add finiteness/sort guards, disambiguate OCR volume tokens from `"1M"`, and defer adaptive `"1wk"`/`"1mo"` lookback to Sprint 2+. |
| **Architecture** | Clean modular layout (`src/data/`, `src/models/`, `src/vision/`, `src/backtester/`, `src/ui/`), Light Sage-Ivory Botanical Editorial UI (`src/ui/theme.py`, `assets/style.css`), `weights_only=True` + `.sha256` sidecars. | Duplicated SHA-256 verification logic (`forecaster.py:44-86` & `signal_classifier.py:34-76`), unbounded lockless `_DATA_CACHE` (`fetcher.py:21`), in-place global model mutation (`app.py:70-74`), and `RandomForestClassifier(..., n_jobs=-1)` oversubscription. | Extract `src/models/_integrity.py`, bound & lock `_DATA_CACHE`, isolate request-local cold-start models, and fail closed on corrupt checkpoints. |
| **Delivery** | GitHub Actions CI (`python 3.10–3.13`), `ruff`, `pytest-cov`, `scripts/train.py`, `scripts/eval_ocr.py`, `Dockerfile`. | `requirements.txt:20` lists `gradio>=5.0.0` despite Gradio 6 `launch()` kwargs (`app.py:599`); `ci.yml` lacks `permissions`, `concurrency`, `timeout-minutes`, and `--cov-fail-under`; `eval_ocr.py` lacks `--min-accuracy` gate; `README.md` describes stale Dark UI & 21 features. | Align `gradio>=6.0.0`, harden `ci.yml` & `Dockerfile`, add `eval_ocr.py --min-accuracy`, and align `README.md` / `CHANGELOG.md` + BMAD/Agile docs. |

### Prioritization Scoring Rubric
Each finding is scored using:
$$\text{Priority Score} = \frac{\text{Impact (1–5)} \times \text{Confidence (1–5)}}{\text{Effort (1–5)}}$$
- **Severity:** `HIGH` (security, silent data/evaluation leakage, concurrency corruption, or broken runtime contract) vs. `MEDIUM` (reliability, observability, maintainability, or documentation drift).

---

## 2. Detailed Impact Audit Across All 6 Project Areas

### Area 1 — Core ML/RL & Backtesting (`src/models/`, `src/backtester/`, `scripts/train.py`)

> **RL Implementation Status Note:** Although the Hugging Face Space title in `README.md:1` is `Stock Prediction Model With RL-ML`, **Reinforcement Learning (RL) is currently unimplemented** (`README.md:45`). The active production pipeline consists of supervised classification (`SignalClassifier` in `src/models/signal_classifier.py`) and deep sequence forecasting (`PriceTrajectoryForecaster` BiLSTM + Temporal Self-Attention in `src/models/forecaster.py` and `src/models/bilstm_arch.py`), gated by `evaluate_consensus()` (`src/models/consensus.py`) and evaluated via `StrategyBacktester` (`src/backtester/metrics.py`) and `WalkForwardValidator` (`src/backtester/walk_forward.py`). Sprint 1 hardens this active pipeline; RL policy-agent design and offline environment integration are scoped to **Sprint 2+** (`docs/agile/BACKLOG.md`).

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A1-01** | **Multi-step target horizon leakage & coupled conformal calibration in `PriceTrajectoryForecaster`** (`src/models/forecaster.py:276-290, 380-421, 227-250`). `_train_dl_model()` splits `X_raw` at `split_row = max(self.SEQ_LEN + 1, int(total_rows * 0.8))` without reserving a `self.forecast_horizon` (14-bar) purge gap; `y_train[-1]` looks 14 bars into validation, and `X_val_context` overlaps `y_raw[split_row - 1]`. `_train_sklearn_fallback()` (`405-413`) also lacks a purge gap. Furthermore, `_calibrate_conformal_on_val()` calibrates `conformal_scale` on the *same* validation split used for early stopping (`best_val_loss` selection bias), contributing to `conformal_scale: 5.8575` (`models/training_metrics.json:27`, near the `6.0` cap in `forecaster.py:139`) and negative walk-forward OOS metrics (`mean_sharpe_ratio: -1.49`, `combined_oos_metrics.strategy_total_return_pct: -40.29` across 3 folds in `models/training_metrics.json:32-47`). | **HIGH** | 5 | 5 | 2 | **12.5** | **Sprint 1 (M2)** |
| **A1-02** | **Duplicated SHA-256 sidecar verification logic** (`src/models/forecaster.py:44-86` & `src/models/signal_classifier.py:34-76`). `_SHA256_HEX_RE`, `_sha256_sidecar_path`, `_write_sha256_sidecar`, and `_verify_sha256_sidecar` are duplicated byte-for-byte across both files, creating security maintenance drift risk. | **HIGH** | 4 | 5 | 1 | **20.0** | **Sprint 1 (M2)** (`src/models/_integrity.py`) |
| **A1-03** | **Missing chronological sort, finiteness checks & thread oversubscription** (`src/models/forecaster.py:270-275, 400-436, 587-640`; `src/models/signal_classifier.py:173-204, 255, 333-376`; `src/backtester/walk_forward.py:41-95`). Unsorted `DatetimeIndex` frames cause future-to-past fold leakage; missing `np.isfinite` validation allows `NaN`/`Inf` propagation in inference (`predict_signal`, `predict_series`, `_predict_dl`, `_predict_sklearn`) and sklearn fallback uncertainty (`BB_width` at `forecaster.py:604`). `RandomForestClassifier(..., n_jobs=-1)` (`signal_classifier.py:255`) risks thread contention under concurrent Gradio requests. | **MEDIUM** | 4 | 5 | 2 | **10.0** | **Sprint 1 (M2)** |
| **A1-04** | **Open-position blindness & parameter guards in `StrategyBacktester` / `WalkForwardValidator`** (`src/backtester/metrics.py:24-27, 55-169`; `src/backtester/walk_forward.py:25-39`). `StrategyBacktester.__init__` accepts `initial_capital <= 0` or `fee < 0`. When a backtest ends with `position == 1` (open Long), `trade_returns` only counts closed trades, omitting visibility into `open_position` and `unrealized_trade_return_pct`. `WalkForwardValidator.__init__` does not guard `forward_periods < 1`. | **MEDIUM** | 3 | 5 | 1 | **15.0** | **Sprint 1 (M2)** |
| **A1-05** | **Unimplemented RL agent & low 5-class OOS accuracy on single-asset `BTC-USD`** (`README.md:1, 45`; `models/training_metrics.json:14, 32-47`). Stored `BTC-USD` classifier OOS accuracy is `0.283` (5-class random baseline = `0.20`), and walk-forward `mean_directional_hit_rate_pct` is `46.31%`. RL policy optimization (`PPO`/`DQN` gymnasium environment) and multi-asset `v2_stationary` retraining/calibration are out of scope for Sprint 1 stabilization. | **MEDIUM** | 4 | 4 | 5 | **3.2** | **Sprint 2+** |

---

### Area 2 — Technical Indicators & Data Fetcher (`src/data/`, `src/config.py`)

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A2-01** | **Unbounded, lockless `_DATA_CACHE` & multi-ticker / duplicate-column fragility** (`src/data/fetcher.py:21, 55-76, 80-184`). `_DATA_CACHE` has no `threading.Lock`, no max-entry eviction (unbounded memory growth in a long-running Gradio server), and never purges expired entries. `fetch_data()` does not strip/validate `ticker` (space-separated tickers like `"BTC-USD ETH-USD"` pass to `yf.download`, creating duplicate level-0 columns after MultiIndex flattening at line 142 and breaking downstream Series expectations). `resolve_period()` (`55-76`) checks `INTRADAY_MAX_PERIOD.get(interval)` case-sensitively (`"1H"` misses `"1h"`). | **HIGH** | 4 | 5 | 2 | **10.0** | **Sprint 1 (M3)** |
| **A2-02** | **Missing OHLC column validation & chronological sorting in `TechnicalIndicatorEngine`** (`src/data/indicators.py:37-199`). `add_all_indicators()` does not verify `High`, `Low`, `Close` upfront before calling `ta` indicators and does not sort an unsorted `DatetimeIndex` prior to rolling/EMA calculations. | **MEDIUM** | 4 | 5 | 1 | **20.0** | **Sprint 1 (M3)** |
| **A2-03** | **`"1wk"`/`"1mo"` timeframe vs `EMA200` `MIN_ROWS_REQUIRED=200` & hardcoded `period="2y"`** (`src/config.py:37-38, 52-77`; `src/data/indicators.py:29`; `app.py:253, 510`). `app.py:253` hardcodes `period="2y"` for all timeframes, and `TechnicalIndicatorEngine` enforces `EMA200` (`MIN_ROWS_REQUIRED = 200` at `indicators.py:29`). Under `period="2y"`, `"1wk"` yields ~104 bars and `"1mo"` yields ~24 bars—both `< 200`, causing `add_all_indicators()` to return an empty DataFrame (`app.py:272-284`). Meanwhile `"1mo"` is listed in `INTERVAL_BARS_PER_YEAR_*`, `ocr_engine.py`, and `forecaster.py`, but omitted from `SUPPORTED_TIMEFRAMES` (`src/config.py:38`). Keeping `SUPPORTED_TIMEFRAMES` unchanged in Sprint 1 prevents exposing a guaranteed-failing `"1mo"` option in the UI dropdown (`app.py:510`), while interval-aware lookback (`"10y"`/`"max"`) and adaptive EMA warm-up are scoped to Sprint 2+. | **MEDIUM** | 3 | 5 | 3 | **5.0** | **Sprint 1 (Guard/Doc) & Sprint 2+ (Adaptive Lookback)** |

---

### Area 3 — OCR Pipeline & Evaluation (`src/vision/ocr_engine.py`, `scripts/eval_ocr.py`)

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A3-01** | **`parse_timeframe()` volume-suffix collision (`"Vol 1M"` → `"1mo"`)** (`src/vision/ocr_engine.py:229-260`). `parse_timeframe()` executes `re.search(r"\b1M\b", raw_combined)` (`line 240`) before stripping volume tokens (`Vol 1M`, `51.08M`, `100K`). Any TradingView header showing `"AAPL 1D ... Vol 1M"` misclassifies timeframe `"1D"` as `"1mo"`. | **HIGH** | 5 | 5 | 1 | **25.0** | **Sprint 1 (M3)** |
| **A3-02** | **Ticker suffix omission (`"=F"`), `C:`/`C=` price punctuation, & image bounds** (`src/vision/ocr_engine.py:135-177, 210-213, 272`). `parse_ticker()` (`210-213`) strips `"-USD"`, `"=X"`, `"^"` from `FALLBACK_TICKERS` (`config.py:22-36`) but omits `"=F"` (`GC=F`, `CL=F`). `parse_price()` (`272`) misses `C:218.11` / `C=218.11`. `preprocess_image()` (`143-171`) reads arbitrary file sizes without a max-byte guard and does not normalize float `[0..1]`/`uint16` arrays to `uint8`. | **MEDIUM** | 3 | 5 | 1 | **15.0** | **Sprint 1 (M3)** |
| **A3-03** | **`scripts/eval_ocr.py` summary gaps & missing accuracy threshold gate** (`scripts/eval_ocr.py:36-120`). `eval_ocr.py` computes per-sample `price_error_pct` and `status: "fallback"` but omits `fallback_count`, `ticker_accuracy_pct`, `timeframe_accuracy_pct`, `price_within_1pct`, and `mean_price_error_pct` from the summary JSON, and exits `0` even when `accuracy_pct == 0.0` (e.g., when EasyOCR weights fail to load or fallback activates). | **MEDIUM** | 3 | 5 | 1 | **15.0** | **Sprint 1 (M3)** |

---

### Area 4 — App / UI (`app.py`, `src/ui/`, `assets/style.css`)

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A4-01** | **XSS / HTML injection surface & global state / OCR concurrency races** (`app.py:69-78, 101-107, 242-365, 506`; `src/ui/charts.py:422-429, 557`). `override_ticker` (`app.py:506`) sets `allow_custom_value=True`; user-controlled `final_ticker` and OCR strings are interpolated unescaped into `_format_banner()` (`gr.HTML` at `app.py:101-107, 302-360`) and Plotly HTML titles (`charts.py:424, 557`). `get_ocr_engine()` (`app.py:69-78`) lacks a `threading.Lock`. Global `classifier` and `forecaster` (`app.py:70-74`) are mutated in place during cold-start training (`predict_signal` / `forecast_trajectory`), causing cross-session ticker poisoning and race conditions; additionally, a `load_model()` integrity failure (`.sha256` mismatch) silently falls through to cold-start training instead of failing closed. | **HIGH** | 5 | 5 | 2 | **12.5** | **Sprint 1 (M4)** |
| **A4-02** | **Division-by-zero guard, inconsistent error returns & dead `forecast_eval` computation** (`app.py:155-159, 256-268, 291, 380`). `app.py:291` computes `abs(ocr_price - live_price) / live_price` without checking `live_price > 0`. `raw_df.empty` (`app.py:256-268`) renders a 320px `_empty_equity_fig` in the 610px `forecast_chart` slot and returns `""` for `sanity_banner`. `_compute_oos_metrics` (`app.py:155-159`) computes `AccuracyEvaluator.evaluate_forecast` and discards it (`_` at `app.py:380`). | **MEDIUM** | 3 | 5 | 1 | **15.0** | **Sprint 1 (M4)** |
| **A4-03** | **Browser E2E / Playwright UI regression coverage absent** (`tests/test_app_ui.py`). UI tests cover Plotly figures, theme tokens, and `analyze_chart_pipeline()`, but lack live browser rendering/DOM checks. | **MEDIUM** | 3 | 4 | 4 | **3.0** | **Sprint 2+** |

---

### Area 5 — Testing, CI/CD, Packaging & Docker (`.github/workflows/ci.yml`, `pyproject.toml`, `requirements.txt`, `Dockerfile`, `tests/`)

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A5-01** | **Gradio version mismatch (`requirements.txt:20` vs `app.py:599`)** (`requirements.txt:20`, `app.py:599-607`). `app.py` uses Gradio 6's `ui.launch(..., theme=..., css=..., head=...)` API (running `gradio 6.0.2`), while `requirements.txt:20` specifies `gradio>=5.0.0`, which raises `TypeError` on Gradio 5.x. | **HIGH** | 5 | 5 | 1 | **25.0** | **Sprint 1 (M4)** |
| **A5-02** | **CI workflow permissions/coverage gate, `pyproject.toml` dependencies, & `Dockerfile` bloat/EasyOCR path** (`.github/workflows/ci.yml:1-49`; `pyproject.toml:1-37`; `Dockerfile:17, 29-31`). `.github/workflows/ci.yml` lacks `permissions: contents: read`, `concurrency` cancellation, `timeout-minutes`, an import smoke check, and `--cov-fail-under=85`. `pyproject.toml` omits `[project] dependencies` (breaking `pip install .`). `Dockerfile:17` installs `build-essential` unnecessarily and lacks `EASYOCR_MODULE_PATH=/app/.easyocr` owned by `appuser`. | **MEDIUM** | 4 | 5 | 2 | **10.0** | **Sprint 1 (M4)** |

---

### Area 6 — Documentation Alignment (`README.md`, `CHANGELOG.md`, Docstrings)

| ID | Finding & Evidence (`file:line`) | Severity | Impact | Conf | Effort | Score | Sprint Mapping |
|---|---|---|---|---|---|---|---|
| **A6-01** | **Stale `README.md` & indicator docstrings vs. implemented system** (`README.md:18, 36, 43, 50-75, 104-108`; `src/data/indicators.py:6-14, 41`). `README.md:18` shows `Gradio_5%2B`; `README.md:36` and `indicators.py:6, 41` claim `"21 Technical Features"` instead of `v2_stationary` (20 default) + `v1_raw` (21 legacy) across 28 engineered columns; `README.md:43, 52` describe `"3-Zone Dark Terminal UI"` / `"dark terminal stylesheet"` instead of the Light Sage-Ivory Botanical Editorial Theme (`src/ui/theme.py` + `assets/style.css`); `README.md:50-75, 104-108` omit `src/ui/theme.py`, `.sha256` sidecars, `models/training_metrics.json`, `--schema`/`--folds` flags, and `scripts/eval_ocr.py`. | **MEDIUM** | 4 | 5 | 1 | **20.0** | **Sprint 1 (M1 & M3)** |

---

## 3. Non-Negotiable Compatibility Invariants

All Sprint 1 changes must preserve the following invariants:
1. **Saved Checkpoints Untouched:** `models/dl_forecaster.pth`, `models/dl_forecaster.pth.sha256`, `models/signal_classifier.pkl`, `models/signal_classifier.pkl.sha256`, and `models/training_metrics.json` must remain intact and pass `.sha256` verification.
2. **Schema & Checkpoint Backward Compatibility:** Both `v2_stationary` (`STATIONARY_FEATURE_COLS`, 20 features, default) and `v1_raw` (`FEATURE_COLS`, 21 features) remain supported, including warn-and-adopt checkpoint schema adoption and legacy no-sidecar / `weights_only=False` fallback contracts (`tests/test_models_inference.py`).
3. **Public Defaults & Signatures:** Preserve `FEATURE_SCHEMA_VERSION = "v2_stationary"`, `DEFAULT_TICKER = "BTC-USD"`, `DEFAULT_TIMEFRAME = "1d"`, `SUPPORTED_TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "1d", "1wk"]`, `INITIAL_CAPITAL = 10000.0`, `TRANSACTION_FEE = 0.001`, and `MarketDataFetcher.fetch_data(..., period="2y", ...)` call contract (`tests/test_app_ui.py:235`).
4. **Offline Test Isolation:** All tests in `tests/` must run offline without network calls or mutating `models/`, using `tmp_path` and mocks.
