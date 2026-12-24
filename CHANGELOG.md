# Changelog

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
