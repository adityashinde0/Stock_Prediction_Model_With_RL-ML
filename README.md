---
title: Stock Prediction Model With RL-ML
emoji: 📈
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

<div align="center">
  <h1>📈 Stock Vision Predictor</h1>
  <p>
    <b>An open-source, multi-modal ML system combining TradingView chart OCR, quantitative technical analysis, supervised signal classification, and BiLSTM trajectory forecasting.</b>
  </p>

[![Python 3.10 - 3.13](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Gradio UI](https://img.shields.io/badge/UI-Gradio_6%2B-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/adityashinde0/Stock_Prediction_Model_With_RL-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/adityashinde0/Stock_Prediction_Model_With_RL-ML/actions/workflows/ci.yml)

</div>

> **Disclaimer:** This project is strictly for **educational and research purposes**. It does **not** constitute financial, investment, or trading advice.

---

## 🚀 Overview

Upload a candlestick chart screenshot (e.g., from TradingView) or pick any `yfinance` ticker via Manual Overrides. The pipeline:

1. **Extracts Chart Metadata** via lazy-loaded `EasyOCR` (crops out TradingView's right-hand Watchlist, parses glued `O/H/L/C` Close prices, distinguishes `1m` vs `1M`, normalizes pairs like `XAU/USD`/`GOLD` → `GC=F` and `USOIL` → `CL=F`, and reports honest fallback status when OCR is unavailable).
2. **Synchronizes Market Data** via `yfinance` with automatic intraday period clamping and in-memory TTL caching (no silent fallback to an unrelated ticker).
3. **Engineers 28 Technical Columns (`v2_stationary` 20 + `v1_raw` 21)** while preserving the exact `DatetimeIndex` and using asset/interval-aware volatility annualization (`365` for crypto, `252` for equities). The default `v2_stationary` schema uses 20 scale-invariant features (`EMA7_21_ratio`, `EMA21_50_ratio`, `EMA50_200_ratio`, normalized MACD, rolling `OBV_zscore`), while `v1_raw` (21 features) remains supported for backward-compatible checkpoints.
4. **Predicts 5-Class Trading Signals** (`STRONG SELL` to `STRONG BUY`) using `XGBoost` (or `RandomForestClassifier` fallback) trained chronologically with leak-free quantile binning.
5. **Forecasts 14-Period Price Trajectories** using a PyTorch **Bidirectional LSTM + Temporal Self-Attention + Monte Carlo Dropout** (with train-only `StandardScaler`, deterministic seeding, safe `weights_only=True` + `.sha256` sidecar verification, and `MultiOutputRegressor` fallback).
6. **Evaluates Honestly** via a strictly out-of-sample chronological holdout backtest using **model-predicted signals** (Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, Closed/Open Trade tracking, and 5-bar directional hit rate).
7. **Renders a Light Sage-Ivory Botanical Editorial UI (`Gradio 6+`)** with Plotly **Candlesticks + Probability Fan + Volume + RSI(14)** subplots, optional EMA20/EMA50 overlays, Equity Curve & Drawdown tabs, and signal-aware Long/Short/Neutral risk management levels.

> *Note on RL status:* Alongside the active **Supervised ML (`SignalClassifier`) + Deep Learning (`PriceTrajectoryForecaster` BiLSTM + Attention)** pipeline, an offline **Gymnasium-compatible RL module (`src/models/rl_agent.py`: `TradingEnvironment` + `DQNTradingAgent`)** is now available via `scripts/train.py --train-rl` for side-by-side out-of-sample benchmarking against `SignalClassifier`.

---

## 🏗️ Project Structure

```text
app.py                      # Gradio 6+ editorial dashboard orchestration (lazy OCR, narrow GPU leases)
assets/style.css            # Light Sage-Ivory Botanical Editorial stylesheet
docs/
  bmad/
    IMPACT_AUDIT.md         # BMAD impact audit across all 6 project areas
    ARCHITECTURE_AND_PRD.md # Production-readiness PRD, schemas, & security architecture
  agile/
    BACKLOG.md              # Prioritized epics & user stories (WSJF)
    SPRINT_PLAN.md          # Sprint 1 milestones, verification gates, & Sprint 2+ roadmap
models/
  signal_classifier.pkl     # Trained 5-class classifier + .sha256 integrity sidecar
  dl_forecaster.pth         # Trained BiLSTM+Attention checkpoint + .sha256 integrity sidecar
  training_metrics.json     # Offline training & walk-forward CV summary
scripts/
  train.py                  # Offline v2_stationary training & walk-forward CV CLI
  eval_ocr.py               # Automated OCR accuracy benchmark & threshold gate
src/
  config.py                 # Centralized paths, v1/v2 FEATURE_COLS, interval limits, annualization
  data/
    fetcher.py              # yfinance ingestion, intraday period clamping, bounded thread-safe TTL cache
    indicators.py           # 28 engineered columns supporting v2_stationary (20) & v1_raw (21)
  models/
    _integrity.py           # Shared SHA-256 sidecar writer & constant-time verifier
    bilstm_arch.py          # PyTorch BiLSTM + Temporal Self-Attention nn.Module
    signal_classifier.py    # Leak-free XGBoost / RandomForest 5-class classifier (+ multi-asset)
    forecaster.py           # Leak-free BiLSTM + MC Dropout + split-conformal calibration
    rl_agent.py             # Gymnasium-compatible TradingEnvironment & offline DQNTradingAgent
    consensus.py            # Classifier vs trajectory drift agreement gate
  vision/
    ocr_engine.py           # Watchlist-aware TradingView OCR & honest fallback
  backtester/
    metrics.py              # Sharpe, Sortino, MDD, Win Rate, Profit Factor, equity curve
    accuracy.py             # RMSE, safe MAPE, Directional Accuracy
    walk_forward.py         # Expanding-window chronological walk-forward validator
  ui/
    theme.py                # Light Sage-Ivory Gradio theme, ribbon backdrop, & empty-state figure
    charts.py               # 3-subplot Plotly chart, Equity Curve, & signal-aware Risk Card
tests/                      # Unit & integration tests (conftest + tmp_path isolation)
pyproject.toml              # pytest & ruff configuration, dependencies, optional dev/hf extras
```

---

## 🛠️ Quickstart

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/adityashinde0/Stock_Prediction_Model_With_RL-ML.git
cd Stock_Prediction_Model_With_RL-ML

python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or cu121 for GPU
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
```
*(For Hugging Face ZeroGPU Spaces, install `spaces` via `pip install ".[hf]"` or add it to your Space environment.)*

### 3. Train Models Offline (Recommended)
```bash
# Single-asset v2_stationary training + walk-forward CV
python scripts/train.py --ticker BTC-USD --period auto --interval 1d --horizon 14 --schema v2_stationary --folds 3

# Multi-asset v2_stationary classifier pretraining (per-asset purge gaps)
python scripts/train.py --tickers BTC-USD,AAPL,MSFT,EURUSD=X --interval 1d --schema v2_stationary

# Optional RL DQN agent training & side-by-side OOS benchmark vs SignalClassifier
python scripts/train.py --ticker BTC-USD --interval 1d --train-rl --rl-episodes 15
```
Saves `models/signal_classifier.pkl`, `models/dl_forecaster.pth` (and optional `models/rl_dqn_agent.pth`), matching `.sha256` sidecars, and `models/training_metrics.json`. Use `--schema v1_raw` for legacy 21-feature checkpoints, `--period auto` for interval-aware lookback (`1wk` → `10y`, `1mo` → `max`), or `--folds` to adjust expanding-window walk-forward CV splits.

### 4. Launch the Dashboard
```bash
python app.py
```
Open `http://127.0.0.1:7860`. (Set `GRADIO_INBROWSER=1` to auto-open a browser tab.)

---

## 🧪 Testing, Linting & OCR Evaluation

```bash
ruff check src/ tests/ scripts/ app.py
pytest --cov=src --cov-report=term-missing --cov-fail-under=85
python scripts/eval_ocr.py --cpu --no-download --min-accuracy 80
```

All tests are offline and isolate saved artifacts using `tmp_path` so local `models/` checkpoints are never overwritten.

---

## 📋 BMAD & Agile Planning Documentation

- [BMAD Impact Audit](docs/bmad/IMPACT_AUDIT.md) — Business, Mission, Architecture, and Delivery impact audit across all 6 project areas.
- [PRD & Target Architecture](docs/bmad/ARCHITECTURE_AND_PRD.md) — Production-readiness requirements, end-to-end dataflow, feature schemas, and security/integrity contracts.
- [Agile Product Backlog](docs/agile/BACKLOG.md) — WSJF-prioritized epics and user stories for Sprint 1 and Sprint 2+.
- [Sprint Plan & Roadmap](docs/agile/SPRINT_PLAN.md) — Sprint 1 milestone breakdown, verification gates, and release readiness checklist.

---

## 📄 License
Licensed under the MIT License — see [LICENSE](LICENSE).
