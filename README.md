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
[![Gradio UI](https://img.shields.io/badge/UI-Gradio_5%2B-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/adityashinde0/Stock_Prediction_Model_With_RL-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/adityashinde0/Stock_Prediction_Model_With_RL-ML/actions/workflows/ci.yml)

</div>

> **Disclaimer:** This project is strictly for **educational and research purposes**. It does **not** constitute financial, investment, or trading advice.

---

## 🚀 Overview

Upload a candlestick chart screenshot (e.g., from TradingView) or pick any `yfinance` ticker via Manual Overrides. The pipeline:

1. **Extracts Chart Metadata** via lazy-loaded `EasyOCR` (crops out TradingView's right-hand Watchlist, parses glued `O/H/L/C` Close prices, distinguishes `1m` vs `1M`, normalizes pairs like `XAU/USD`/`GOLD` → `GC=F` and `USOIL` → `CL=F`, and reports honest fallback status when OCR is unavailable).
2. **Synchronizes Market Data** via `yfinance` with automatic intraday period clamping and in-memory TTL caching (no silent fallback to an unrelated ticker).
3. **Engineers 21 Technical Features** while preserving the exact `DatetimeIndex` and using asset/interval-aware volatility annualization (`365` for crypto, `252` for equities).
4. **Predicts 5-Class Trading Signals** (`STRONG SELL` to `STRONG BUY`) using `XGBoost` (or `RandomForestClassifier` fallback) trained chronologically with leak-free quantile binning.
5. **Forecasts 14-Period Price Trajectories** using a PyTorch **Bidirectional LSTM + Temporal Self-Attention + Monte Carlo Dropout** (with train-only `StandardScaler`, deterministic seeding, safe `weights_only=True` checkpointing, and `MultiOutputRegressor` fallback).
6. **Evaluates Honestly** via a strictly out-of-sample chronological holdout backtest using **model-predicted signals** (Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, Trade Count, and 5-bar directional hit rate).
7. **Renders a 3-Zone Dark Terminal UI** with Plotly **Candlesticks + Probability Fan + Volume + RSI(14)** subplots, optional EMA20/EMA50 overlays, and signal-aware Long/Short/Neutral risk management levels.

> *Note on repository name:* The current implementation uses **Supervised ML + Deep Learning (BiLSTM + Attention)**. Reinforcement Learning (RL) is not yet implemented.

---

## 🏗️ Project Structure

```text
app.py                      # Gradio 3-zone app orchestration (lazy OCR, narrow GPU leases)
assets/style.css            # Extracted dark terminal stylesheet
scripts/
  train.py                  # Offline v2_stationary training & walk-forward CV CLI
  eval_ocr.py               # Automated OCR accuracy benchmark across sample screenshots
src/
  config.py                 # Centralized paths, v1/v2 FEATURE_COLS, interval limits, annualization
  data/
    fetcher.py              # yfinance ingestion, intraday period clamping, TTL cache
    indicators.py           # v1 raw + v2_stationary scale-invariant features (preserves DatetimeIndex)
  models/
    bilstm_arch.py          # PyTorch BiLSTM + Temporal Self-Attention nn.Module
    signal_classifier.py    # Leak-free XGBoost / RandomForest 5-class classifier
    forecaster.py           # Leak-free BiLSTM + MC Dropout + split-conformal calibration
    consensus.py            # Classifier vs trajectory drift agreement gate
  vision/
    ocr_engine.py           # Watchlist-aware TradingView OCR & honest fallback
  backtester/
    metrics.py              # Sharpe, Sortino, MDD, Win Rate, Profit Factor, equity curve
    accuracy.py             # RMSE, safe MAPE, Directional Accuracy
    walk_forward.py         # Expanding-window chronological walk-forward validator
  ui/
    charts.py               # 3-subplot Plotly chart, Equity Curve, & signal-aware Risk Card
tests/                      # Unit & integration tests (conftest + tmp_path isolation)
pyproject.toml              # pytest & ruff configuration, optional dev/hf extras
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
python scripts/train.py --ticker BTC-USD --period 2y --interval 1d --horizon 14
```
Saves `models/signal_classifier.pkl`, `models/dl_forecaster.pth`, and `models/training_metrics.json`.

### 4. Launch the Dashboard
```bash
python app.py
```
Open `http://127.0.0.1:7860`. (Set `GRADIO_INBROWSER=1` to auto-open a browser tab.)

---

## 🧪 Testing & Linting

```bash
ruff check src/ tests/ scripts/ app.py
pytest --cov=src --cov-report=term-missing
```

All tests are offline and isolate saved artifacts using `tmp_path` so local `models/` checkpoints are never overwritten.

---

## 📄 License
Licensed under the MIT License — see [LICENSE](LICENSE).
