# Changelog

## [0.5.0] (2026-12-28) — Global Full-History Ingestion, News & Shock Context (`v4_context`), Persistent Memory & Self-Learning Loop
### Added
- **Full Listing History & Global Market Coverage (`R1`)**:
  - Added `MarketDataFetcher.fetch_full_history()` (`period="max"` + `Ticker.history("max")` fallback), split/dividend-safe incremental disk caching (`1e-4` overlap verification), dynamic `currency`/`shortName` metadata, and `EXCHANGE_CLOSE_CUTOFF_UTC` per global exchange suffix (`.NS`, `.BO`, `.L`, `.T`, `.DE`, `.PA`, `.HK`, `.TO`, `.AX`, `.SS`, `.SZ`, `.SW`, `.KS`, `.SI`, crypto, FX, indices).
  - Added `adaptive_warmup=True` (`60..199` bars) in `TechnicalIndicatorEngine`, short-IPO `quantile_gb` fallback in `PriceTrajectoryForecaster`, trading-day `BDay` vs 24/7 trajectory stepping, and multi-currency formatting (`_format_price`).
  - Extended `ChartOCREngine` to parse TradingView exchange prefixes (`NSE:`, `BSE:`, `LSE:`, `TSE:`, `XETR:`, `HKEX:`, `TSX:`, `ASX:`) and international/numeric tickers (`7203.T`, `0700.HK`, `RELIANCE.NS`).
- **Free Multi-Source News & Causal Pre-Archive Shock Context (`R2`)**:
  - Added `src/data/news_engine.py` (`NewsEngine` + zero-bloat `FinancialLexiconScorer`) ingesting `yfinance`, Google News RSS (with `shortName` resolution), and Yahoo Finance Headline RSS with UTC normalization and future-skew filtering.
  - Added `src/data/anomaly_detector.py` computing strictly causal (`<= t`) shock features (`Return_ZScore_20`, `Volume_Shock_ZScore_20`, `Gap_Shock` with `Open > 0` guard, `Event_Shock_Score`, `Days_Since_Shock`) and `summarize_historical_shocks()`.
  - Introduced `FEATURE_SCHEMA_V4 = "v4_context"` (35 features), exchange-aware causal alignment (`published_at <= bar_close_utc`), and bounded post-model `apply_news_sentiment_adjustment()` (`<= ±8%` class mass, `<= ±1.0%` drift).
- **Persistent SQLite Memory & Gated Self-Learning Loop (`R3`)**:
  - Added `src/storage/memory_store.py` (`MemoryStore`, SQLite WAL: `schema_meta`, `news_articles`, `predictions`, `prediction_outcomes`, `model_updates`) persisting both `ticker` and `chart_image` predictions with OCR contamination tagging.
  - Added `src/models/self_learning.py` (`PredictionEvaluator` + `SelfLearningPipeline`) and `scripts/evaluate_and_update.py` for idempotent dual-horizon settlement (`signal_5bar`, `trajectory_14bar`), miss categorization, chronological holdout-isolated error upweighting (`<= 1.25x`), non-regression gates, and atomic `.bak` rollback.
  - Upgraded Gradio UI (`app.py`, `src/ui/charts.py`, `assets/style.css`) with full-history/memory/news toggles, News & Historical Shock Context card, and **Prediction Memory & Self-Learning** tab.
- **Controlled Multi-Market Benchmark, Research Report & Promoted Checkpoints (`R4`)**:
  - Added `scripts/benchmark_models.py` and executed live parity + 7-market (`55,591`-bar) evaluation (`BTC-USD`, `AAPL`, `MSFT`, `RELIANCE.NS`, `AZN.L`, `7203.T`, `SAP.DE`), confirming `gpu_gate_passed=False` (`KEEP_CPU_ONLY`: `random_forest` `0.58` Sharpe vs `gru_compact` `0.55`; `quantile_gb` `0.049592` RMSE vs `bilstm_attention` `0.049931`).
  - Authored `docs/RESEARCH_AND_ARCHITECTURE.md` and promoted `v4_context` `MULTI_ASSET` `hist_gb` + `quantile_gb` checkpoints (`66.95%` OOS classifier accuracy, `80.36%` OOS interval coverage, `BTC-USD` 5-fold WF Sharpe `+0.29` / PF `1.20` vs prior `-1.49` / `0.38`, 5-market mean Sharpe `0.51`).

### Changed
- **Lightweight CPU-First Packaging (`requirements.txt`, `pyproject.toml`)**: Bumped version to `0.5.0`, added `gymnasium>=0.29.0`, and moved optional heavy binaries (`xgboost`, `lightgbm`, `vaderSentiment`, `transformers`) out of mandatory core requirements into `pyproject.toml` optional extras (`gboost`, `nlp`).

## [0.4.0] (2026-12-28) — Sprint 2: Adaptive Timeframes, RL Agent, Multi-Asset Pretraining & E2E Tests
### Added
- **Adaptive Weekly & Monthly Lookbacks (`DATA-201`)**: Enabled `"1mo"` in `SUPPORTED_TIMEFRAMES` and added `INTERVAL_RECOMMENDED_PERIOD` / `get_recommended_period()` in `src/config.py` (`"1wk"` → `"10y"`, `"1mo"` → `"max"`) wired into `app.py` and `scripts/train.py`.
- **Reinforcement Learning Environment & DQN Agent (`ML-201`)**: Added `src/models/rl_agent.py` with a Gymnasium-compatible `TradingEnvironment` (transaction fees, drawdown-penalized reward, zero future leakage), PyTorch `DQNTradingAgent` (`.sha256` sidecar + `weights_only=True`), and `benchmark_rl_vs_classifier()` for apples-to-apples out-of-sample comparison via `StrategyBacktester`.
- **Multi-Asset `v2_stationary` Classifier Training (`ML-202`)**: Added `SignalClassifier.train_multi_asset()` (per-asset forward return & purge gap pooling to prevent cross-asset leakage) plus `--tickers`, `--period auto`, `--train-rl`, and `--rl-episodes` CLI flags in `scripts/train.py`. Skips single-asset mismatch warning when `trained_ticker == "MULTI_ASSET"`.
- **UI End-to-End Smoke Suite (`UI-201`)**: Added `tests/test_ui_e2e.py` verifying HTTP 200 HTML shell, theme config, and component contract via FastAPI `TestClient`, plus an optional headless Chromium Playwright test.
- **Verified Live EasyOCR Benchmark**: `python scripts/eval_ocr.py --cpu --no-download` achieved **5/5 (100.0% exact ticker & timeframe, 0.0% mean price error, 0 fallbacks)** across `NVDA`, `IBM`, `GC=F`, `AAPL`, and `CL=F`.

## [0.3.1] (2026-12-27) — BMAD / Agile Production Hardening & Documentation Alignment
### Added
- **BMAD & Agile Planning Suite**: Authored `docs/bmad/IMPACT_AUDIT.md`, `docs/bmad/ARCHITECTURE_AND_PRD.md`, `docs/agile/BACKLOG.md`, and `docs/agile/SPRINT_PLAN.md` covering all 6 project areas, security/integrity invariants, and Sprint 1 / Sprint 2+ roadmaps.
- **Shared Checkpoint Integrity Helper (`src/models/_integrity.py`)**: Consolidated SHA-256 sidecar generation and constant-time verification across `SignalClassifier` and `PriceTrajectoryForecaster`.
- **OCR Evaluation Metrics & Gate (`scripts/eval_ocr.py`)**: Added `fallback_count`, `ticker_accuracy_pct`, `timeframe_accuracy_pct`, `price_within_1pct`, `mean_price_error_pct`, and `--min-accuracy` CLI threshold gating.
- **Open-Position Backtest Visibility (`src/backtester/metrics.py`)**: Added `open_position` and `unrealized_trade_return_pct` reporting plus `initial_capital > 0` and `fee >= 0` parameter guards.

### Fixed & Hardened
- **ML Leakage & Validation Guards**: Enforced `forecast_horizon` purge gaps and decoupled conformal calibration validation in `PriceTrajectoryForecaster`, monotonic `DatetimeIndex` sorting before train/CV splits, `np.isfinite` feature validation, and `RandomForestClassifier(..., n_jobs=1)`.
- **Data Fetcher & Indicators**: Added `threading.RLock()` and bounded eviction (`128` entries) on `_DATA_CACHE`, ticker/duplicate-column validation, case-insensitive `resolve_period()`, and upfront OHLC + chronological sort validation in `TechnicalIndicatorEngine`.
- **OCR Parsing & Image Bounds**: Disambiguated volume tokens (`Vol 1M`, `51.08M`) from `"1M"` monthly timeframe, added `=F` suffix stripping and `C:`/`C=` Close price matching, and enforced image byte-size (`25 MiB`) and dtype normalization bounds.
- **Web App Security & Concurrency (`app.py`, `src/ui/charts.py`)**: Escaped dynamic strings with `html.escape()`, added `_ocr_lock` and `_model_lock`, isolated cold-start training per request, failed closed on corrupt `.sha256` checkpoints, and guarded `live_price <= 0`.
- **Packaging, CI/CD & Documentation**: Aligned `gradio>=6.0.0`, added `[project] dependencies` in `pyproject.toml`, hardened `.github/workflows/ci.yml` (`permissions`, `concurrency`, `timeout-minutes`, `--cov-fail-under=85`), set `EASYOCR_MODULE_PATH` in `Dockerfile`, and aligned `README.md` with Gradio 6+, `v2_stationary` (20) / `v1_raw` (21) features, Light Sage-Ivory Botanical Editorial Theme, and CLI flags.

## v0.3.0 (2026-12-24) — BMAD / Six Hats / Agile Release
### Added
- **Stationary Feature Schema (`v2_stationary`)**: Scale-invariant trend ratios (`EMA7_21_ratio`, `EMA21_50_ratio`, `EMA50_200_ratio`), price-normalized MACD, and rolling `OBV_zscore` (backward-compatible with `v1_raw` checkpoints).
- **Walk-Forward Cross-Validation**: `src/backtester/walk_forward.py` evaluating expanding chronological folds with zero train/test leakage and stitched OOS equity curve.
- **Ensemble Consensus Gate**: `src/models/consensus.py` flagging `ALIGNED`, `PARTIAL`, or `MIXED / CAUTION` when classifier signal and 14-bar trajectory drift disagree.
- **Split-Conformal Calibration**: Empirical validation residual quantile scaling (`conformal_scale`) saved into DL checkpoints alongside `weights_only=True` safe `scaler_stats`.
- **Interactive Equity Curve & Drawdown Tab**: `create_equity_curve_chart()` and `StrategyBacktester.run_backtest(..., return_curve=True)` wired into the Gradio Backtest accordion.
- **BiLSTM Architecture Extraction**: Moved `_BiLSTMAttentionForecaster` into `src/models/bilstm_arch.py`.
- **OCR Evaluation Harness**: `scripts/eval_ocr.py` benchmarking `ChartOCREngine` against the 5 reference TradingView screenshots.
- **Expanded Offline Tests**: Added tests for consensus, walk-forward CV, scale invariance, conformal calibration, sklearn fallback, equity curve chart, and mocked EasyOCR initialization/fallbacks.

## v0.2.0 (2026-12-24) — Audit Stabilization & Modularization
### Fixed
- Fixed broken `pytest` collection (`pyproject.toml`), missing `conftest.py` fixture, and destructive test writes to `models/`.
- Removed oracle `Target` look-ahead leakage in backtesting and hardcoded `74.5%` DA metric.
- Preserved `DatetimeIndex` through `TechnicalIndicatorEngine`, fixed intraday `yfinance` period clamping, and removed silent `BTC-USD` substitution.
- Fixed Watchlist-aware TradingView OCR header cropping, glued `O/H/L/C` Close parsing, `XAU/USD`/`GOLD` normalization, `1m` vs `1M`, stop-word filtering, and honest OCR fallback.
- Fixed RSI/EMA right-alignment, added Volume subplot, signal-aware Long/Short/Neutral Risk Card, lazy EasyOCR initialization, Gradio 6 `css=` launch API, and extracted `assets/style.css` + `src/ui/charts.py`.
- Hardened `Dockerfile`, removed unused dependencies, enforced blocking `ruff` + `--cov=src` in CI, and updated `README.md` with financial disclaimer.
