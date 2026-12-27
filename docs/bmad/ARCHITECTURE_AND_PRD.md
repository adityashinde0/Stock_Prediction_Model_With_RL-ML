# Stock Vision Predictor — Production-Readiness PRD & Target Architecture

**Version:** `0.3.1` (Sprint 1 Target Architecture)  
**Status:** Active Specification  
**Disclaimer:** *Stock Vision Predictor is strictly an educational and quantitative research platform. It does not provide financial, investment, or trading advice.*

---

## 1. Product Requirements Document (PRD)

### 1.1 Product Mission & Target Users
Stock Vision Predictor is a multi-modal quantitative analysis workbench that ingests TradingView chart screenshots (or manual `yfinance` ticker selections), engineers scale-invariant technical features, predicts 5-class trading signals (`STRONG SELL` .. `STRONG BUY`) and 14-period uncertainty-calibrated price trajectories, validates agreement through an ensemble consensus gate, and reports honest out-of-sample (OOS) backtest performance.

- **Primary Users:** Quantitative ML researchers, technical analysts, and students exploring multi-modal computer vision + time-series modeling.
- **Active ML Scope (v0.3.x):** Supervised ensemble classification (`SignalClassifier`) + deep sequence forecasting (`PriceTrajectoryForecaster` BiLSTM with Temporal Self-Attention and Monte Carlo Dropout). *Note:* Reinforcement Learning (RL) referenced in the Space title is **not** implemented in v0.3.x and is tracked in `docs/agile/BACKLOG.md` for Sprint 2+.

### 1.2 Functional Requirements (FR)

| ID | Requirement | Owner Module(s) |
|---|---|---|
| **FR-1** | Extract ticker, timeframe, and Close price from TradingView headers while cropping out the right-hand Watchlist (`width * 0.72`, `height * 0.18`), distinguishing `1m` vs `1M` without colliding with volume tokens (`Vol 1M`), normalizing pairs (`XAU/USD`/`GOLD` → `GC=F`, `USOIL` → `CL=F`), and reporting honest fallback status (`fallback_used=True`, `confidence_score=0.0`). | `src/vision/ocr_engine.py` |
| **FR-2** | Fetch single-ticker OHLCV history from `yfinance` with intraday lookback clamping (`INTRADAY_MAX_PERIOD`), case-insensitive interval normalization, duplicate-column rejection, and bounded thread-safe TTL caching (never silently substituting `DEFAULT_TICKER` unless `allow_fallback=True`). | `src/data/fetcher.py`, `src/config.py` |
| **FR-3** | Compute 28 engineered technical indicator columns (supporting `v2_stationary` 20-feature default and `v1_raw` 21-feature legacy schemas) while preserving `DatetimeIndex`, enforcing chronological sort order, and validating required OHLC columns. | `src/data/indicators.py`, `src/config.py` |
| **FR-4** | Train and serve `SignalClassifier` (`XGBoost` / `RandomForest` with `n_jobs=1`) and `PriceTrajectoryForecaster` (`BiLSTM + Attention + MC Dropout` / `MultiOutputRegressor` fallback) with strict chronological purge gaps (`forward_periods` / `forecast_horizon`), decoupled conformal calibration, and finite-feature validation. | `src/models/signal_classifier.py`, `src/models/forecaster.py`, `src/models/bilstm_arch.py` |
| **FR-5** | Gate directional alignment (`ALIGNED`, `PARTIAL`, `MIXED`) via `evaluate_consensus()` and run honest OOS backtests (`StrategyBacktester`) using model-predicted signals (reporting closed trades, `open_position`, `unrealized_trade_return_pct`, Sharpe, Sortino, MDD, Win Rate, Profit Factor). | `src/models/consensus.py`, `src/backtester/metrics.py`, `src/backtester/walk_forward.py` |
| **FR-6** | Render the Light Sage-Ivory Botanical Editorial dashboard (`Gradio 6+`) with XSS-escaped banners/titles, thread-safe lazy OCR, request-isolated cold-start models, fail-closed checkpoint error handling, 3-subplot Plotly terminal chart, Risk Management card, and Equity Curve / Drawdown tabs. | `app.py`, `src/ui/charts.py`, `src/ui/theme.py`, `assets/style.css` |
| **FR-7** | Provide offline CLI tooling for reproducible `v2_stationary` training + walk-forward CV (`scripts/train.py`) and automated OCR accuracy benchmarking with threshold gating (`scripts/eval_ocr.py --min-accuracy`). | `scripts/train.py`, `scripts/eval_ocr.py` |

### 1.3 Non-Functional Requirements (NFR)

| Category | Target / Invariant | Verification |
|---|---|---|
| **Security & Integrity** | All checkpoint loads verify `.sha256` sidecars via constant-time `hmac.compare_digest` (`src/models/_integrity.py`). Tampered or malformed sidecars **fail closed** (return `False`, never silently retrain). PyTorch checkpoints load with `weights_only=True` first (`scaler_stats` plain arrays). All user/OCR strings interpolated into HTML or Plotly titles use `html.escape()`. | `tests/test_models_inference.py`, `tests/test_app_ui.py` |
| **Concurrency & Memory** | Shared singletons (`_ocr_engine`, model load gates) are protected by `threading.Lock`. `_DATA_CACHE` uses `threading.RLock()` and a bounded capacity (`MAX_CACHE_ENTRIES = 128`) with TTL (`300s`) and LRU/oldest eviction. Cold-start training uses request-local instances so global state is never mutated across concurrent users. | `tests/test_fetcher.py`, `tests/test_app_ui.py` |
| **Determinism & Leak-Freedom** | Chronological sorting before splits, purged train/test gaps (`forward_periods`, `forecast_horizon`), train-only `StandardScaler` & quantile fitting, and decoupled validation/conformal slices. | `tests/test_models_inference.py`, `tests/test_consensus_walk_forward.py` |
| **Image & Input Bounds** | `preprocess_image()` rejects files > `MAX_IMAGE_BYTES` (`25 MiB`), 0-byte/corrupt payloads, and invalid arrays; `fetch_data()` rejects empty or whitespace-separated multi-ticker strings; `StrategyBacktester` rejects `initial_capital <= 0` or `fee < 0`. | `tests/test_vision_ocr.py`, `tests/test_fetcher.py`, `tests/test_backtester.py` |
| **Observability & CI Gates** | CI enforces Python `3.10–3.13` matrix, `permissions: contents: read`, `concurrency` cancellation, `ruff check src/ tests/ scripts/ app.py`, import smoke test, and `pytest --cov=src --cov-report=term-missing --cov-fail-under=85`. | `.github/workflows/ci.yml` |
| **Regulatory / Disclaimer** | Hugging Face Space YAML frontmatter and explicit educational/research disclaimer remain prominent in `README.md` and UI footer (`src/ui/theme.py`). | `README.md`, `src/ui/theme.py` |

---

## 2. System Context & End-to-End Dataflow

```text
  [TradingView Screenshot]              [Manual Override / CLI]
             │                                     │
             ▼                                     ▼
  ┌─────────────────────────┐           ┌───────────────────────┐
  │ ChartOCREngine          │           │ Override Validation   │
  │ (Lazy EasyOCR, 72%x18%  │           │ & Ticker Sanitization │
  │  header crop, volume-   │           └──────────┬────────────┘
  │  safe 1m vs 1M, C:price)│                      │
  └──────────┬──────────────┘                      │
             └──────────────┬──────────────────────┘
                            ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ MarketDataFetcher (src/data/fetcher.py)                      │
  │ · Case-insensitive resolve_period() intraday clamping        │
  │ · Thread-safe bounded TTL cache (RLock, 128 entries, 300s)   │
  │ · MultiIndex flattening + duplicate-column rejection         │
  └─────────────────────────┬────────────────────────────────────┘
                            ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ TechnicalIndicatorEngine (src/data/indicators.py)            │
  │ · OHLC validation + monotonic DatetimeIndex sort             │
  │ · 28 engineered columns (v2_stationary: 20 | v1_raw: 21)     │
  │ · Asset/interval annualization (365 crypto / 252 equity)     │
  └──────────┬──────────────────────────────┬────────────────────┘
             │                              │
             ▼                              ▼
  ┌─────────────────────────┐    ┌──────────────────────────────┐
  │ SignalClassifier        │    │ PriceTrajectoryForecaster    │
  │ · XGBoost / RF (n_jobs=1)│   │ · BiLSTM + Self-Attention    │
  │ · Purged 5-bar quantiles │   │ · Purged 14-step targets     │
  │ · 5-class probabilities │    │ · MC Dropout + split-conformal│
  │ · .pkl + .sha256 verify │    │ · .pth (weights_only=True)   │
  └──────────┬──────────────┘    └──────────┬───────────────────┘
             └──────────────┬───────────────┘
                            ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ evaluate_consensus() (src/models/consensus.py)               │
  │ · Compares classifier direction vs 14-bar drift (±0.5% band) │
  │ · Outputs ALIGNED | PARTIAL | MIXED badge & rationale        │
  └─────────────────────────┬────────────────────────────────────┘
                            ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ StrategyBacktester (src/backtester/metrics.py)               │
  │ · Last 20% OOS predicted-signal simulation (0.1% fee/side)   │
  │ · Sharpe, Sortino, MDD, Win Rate, Profit Factor, Open Pos    │
  └─────────────────────────┬────────────────────────────────────┘
                            ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ Gradio 6+ Editorial Dashboard (app.py, src/ui/, assets/)     │
  │ · HTML-escaped sanity banner & Plotly titles                 │
  │ · 3-subplot Candlestick/Fan + Volume + RSI(14) + Risk Card   │
  │ · OOS KPIs + Equity Curve & Underwater Drawdown Tabs         │
  └──────────────────────────────────────────────────────────────┘
```

---

## 3. Feature Schema Contracts (`src/config.py`, `src/data/indicators.py`)

`TechnicalIndicatorEngine.add_all_indicators()` computes **28 engineered indicator columns** alongside the 6 raw OHLCV columns (`Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`) for a total of 34 DataFrame columns:

| Schema Identifier | Feature Count | Feature Columns | Purpose |
|---|---|---|---|
| **`v2_stationary`** (`FEATURE_SCHEMA_V2`, **default**) | **20** | **Relative Trend Ratios (4):** `EMA7_21_ratio`, `EMA21_50_ratio`, `EMA50_200_ratio`, `DistEMA200`<br>**Normalized Momentum (4):** `MACD_line_norm`, `MACD_signal_norm`, `MACD_diff_norm`, `RSI`<br>**Relative Volume Flow (1):** `OBV_zscore`<br>**Volatility (5):** `BBH`, `BBL`, `BB_width`, `RealizedVol`, `ATR_norm`<br>**Returns (2):** `Return`, `LogReturn`<br>**Seasonality (4):** `DayOfWeek_sin`, `DayOfWeek_cos`, `Month_sin`, `Month_cos` | Scale-invariant across tickers and price regimes (`100x` price scaling leaves all 20 columns invariant within `< 1e-6`). |
| **`v1_raw`** (`FEATURE_SCHEMA_V1`, **legacy**) | **21** | **Raw Trend (4):** `EMA7`, `EMA21`, `EMA50`, `EMA200`<br>**Raw Momentum (4):** `MACD_line`, `MACD_signal`, `MACD_diff`, `RSI`<br>**Raw Volume (1):** `OBV`<br>**Shared Volatility/Return/Regime/Seasonality (12):** `BBH`, `BBL`, `BB_width`, `RealizedVol`, `ATR_norm`, `Return`, `LogReturn`, `DistEMA200`, `DayOfWeek_sin`, `DayOfWeek_cos`, `Month_sin`, `Month_cos` | Backward compatibility for legacy checkpoints via warn-and-adopt schema detection at load time. |

**Dataframe Warm-up Contract:** Because `EMA200` uses a 200-bar span (`MIN_ROWS_REQUIRED = 200`) and `add_all_indicators()` drops incomplete warm-up rows, callers must supply `> 200` bars (e.g., daily `"2y"` provides ~504–730 bars). Supporting `"1wk"`/`"1mo"` under `EMA200` requires interval-aware lookback periods or adaptive EMA warm-up (scoped for Sprint 2+).

---

## 4. Checkpoint Integrity & Security Architecture

### 4.1 Shared Integrity Helper (`src/models/_integrity.py` — Sprint 1 Milestone 2)
Both `SignalClassifier` and `PriceTrajectoryForecaster` delegate sidecar lifecycle to `src/models/_integrity.py`:
- `sha256_sidecar_path(artifact_path)` → `<artifact_path>.sha256`
- `write_sha256_sidecar(artifact_path)` → writes lowercase 64-hex SHA-256 + filename (`<hex>  <name>\n`)
- `verify_sha256_sidecar(artifact_path)`:
  - **Missing sidecar:** Logs a warning and returns `True` (legacy checkpoint compatibility).
  - **Present sidecar:** Validates 64-char hex format and verifies digest via `hmac.compare_digest`. Returns `False` (**fail-closed**) on malformed text, read failure, or byte mismatch.

### 4.2 PyTorch Safe Deserialization & App Fail-Closed Behavior
1. `PriceTrajectoryForecaster.save_model()` stores `state_dict` tensors + plain JSON-numeric `scaler_stats` (`mean`, `scale`, `var`, `n_samples_seen`) so `torch.load(..., weights_only=True)` succeeds without arbitrary pickle execution.
2. Legacy checkpoints lacking `scaler_stats` fall back to `weights_only=False` with an explicit deprecation warning **only after** `.sha256` verification passes (or sidecar is absent).
3. In `app.py`, when a checkpoint file exists on disk (`classifier.model_path.exists()`, `forecaster.model_path.exists()`, or `forecaster.sklearn_path.exists()`) and `load_model()` returns `False`, the request **fails closed** with an explicit `### ❌ CHECKPOINT INTEGRITY ERROR` response instead of silently training an unverified cold-start model.

### 4.3 Web Concurrency & XSS Mitigations
- **Thread Locks:** `_ocr_lock` guards lazy initialization of `_ocr_engine`; `_model_lock` guards loading shared on-disk checkpoints into global `classifier`/`forecaster`; `_CACHE_LOCK` (`RLock`) guards `_DATA_CACHE`.
- **Request-Local Cold-Start Isolation:** When no saved checkpoint exists on disk, `app.py` instantiates request-local `SignalClassifier` / `PriceTrajectoryForecaster` objects rather than mutating module globals across concurrent Gradio sessions.
- **HTML Escaping:** `html.escape()` wraps all dynamic ticker, timeframe, schema, and error strings interpolated into `_format_banner()` (`gr.HTML`) and Plotly HTML titles (`create_plotly_forecast_chart`, `create_equity_curve_chart`).

---

## 5. Deployment & Environment Contract
- **Runtime:** Python `3.10–3.13`, `gradio>=6.0.0`, CPU PyTorch (`torch>=2.0.0`) or CUDA GPU (`spaces.GPU` on Hugging Face ZeroGPU).
- **Container (`Dockerfile`):** `python:3.11-slim`, non-root `appuser`, system libs (`libgl1`, `libglib2.0-0`, `libgomp1`), `EASYOCR_MODULE_PATH=/app/.easyocr` writable by `appuser`, healthcheck against `http://127.0.0.1:7860/`.
- **Offline Evaluation:** `python scripts/eval_ocr.py --cpu --no-download --min-accuracy <threshold>` provides CI-friendly OCR regression gating when local EasyOCR weights are provisioned.
