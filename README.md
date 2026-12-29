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
    <b>An open-source, multi-modal ML system combining global TradingView chart OCR, full-history international market ingestion, causal news & shock context (<code>v4_context</code>), CPU-first signal/trajectory modeling, and a gated SQLite self-learning loop.</b>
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

Upload a candlestick chart screenshot (e.g., from TradingView) or pick any global `yfinance` ticker via Manual Overrides (US equities, `.NS`/`.BO`, `.L`, `.T`, `.DE`, `.PA`, `.HK`, `.TO`, `.AX`, crypto, FX, indices, commodities). The pipeline:

1. **Extracts Global Chart Metadata** via lazy-loaded `EasyOCR` (crops out TradingView's right-hand Watchlist, parses glued `O/H/L/C` Close prices, distinguishes `1m` vs `1M`, recognizes international/numeric tickers like `7203.T`, `0700.HK`, `RELIANCE.NS`, and `NSE:`/`LSE:`/`TSE:`/`XETR:` prefixes, normalizes `XAU/USD`/`GOLD` → `GC=F` and `USOIL` → `CL=F`, and reports honest fallback status).
2. **Ingests Full Listing History & Multi-Currency Data** via `MarketDataFetcher.fetch_full_history()` (`period="max"` + `Ticker.history("max")` fallback, split/dividend-safe incremental disk caching, adaptive warm-up for 60–199 bar listings, exchange-aware UTC close alignment, and dynamic currency metadata).
3. **Engineers 35 Context-Aware Technical & Causal Shock Features (`v4_context`)** while preserving backward compatibility with `v3_regime` (28), `v2_stationary` (20), and `v1_raw` (21). Pre-archive historical shocks (`Return_ZScore_20`, `Volume_Shock_ZScore_20`, `Gap_Shock`, `Event_Shock_Score`, `Days_Since_Shock`) are computed strictly causally (`<= t`, zero look-ahead) with `Open > 0` and zero-volume CFD guards.
4. **Fuses Free Multi-Source Financial News** (`yfinance` + Google News RSS with `shortName` resolution + Yahoo Finance Headline RSS) scored by a zero-bloat `FinancialLexiconScorer` with strict UTC alignment (`published_at <= bar_close_utc` historically, `<= now_utc` live) and a bounded post-model consensus adjustment (`<= ±8%` probability shift, `<= ±1.0%` drift shift).
5. **Predicts 5-Class Trading Signals & 14-Bar Trajectories (CPU-First)** using regularized `HistGradientBoostingClassifier` (`hist_gb`, triple-barrier labeling, horizon-overlap sample weighting, temperature scaling) and `quantile_gb` / regularized `BiLSTM + Attention` (`conformal_scale`), plus an optional Gymnasium `DQNTradingAgent`.
6. **Persists Predictions & Runs a Gated Self-Learning Loop (`MemoryStore`)**: Logs both `ticker` and `chart_image` predictions (with OCR contamination tagging) into SQLite WAL (`data/stockpred.db`), settles `signal_5bar` and `trajectory_14bar` outcomes idempotently, and runs chronological holdout-isolated candidate evaluation with non-regression gates and atomic `.bak` rollback.
7. **Renders a Light Sage-Ivory Botanical Editorial UI (`Gradio 6+`)** with Plotly **Candlesticks + Probability Fan + Volume + RSI(14)** subplots, multi-currency Risk Management cards, a **News & Historical Shock Context** card, Equity Curve & Drawdown tabs, and a **Prediction Memory & Self-Learning** management tab.

---

## 🏗️ Project Structure

```text
app.py                      # Gradio 6+ editorial dashboard (Market & Chart Analysis + Memory & Self-Learning tabs)
assets/style.css            # Light Sage-Ivory Botanical Editorial stylesheet
docs/
  RESEARCH_AND_ARCHITECTURE.md # Model/library benchmarks, CPU vs 4GB VRAM decision gate, & system architecture
  bmad/
    IMPACT_AUDIT.md         # BMAD impact audit across all 6 project areas
    ARCHITECTURE_AND_PRD.md # Production-readiness PRD, schemas, & security architecture
  agile/
    BACKLOG.md              # Prioritized epics & user stories (WSJF)
    SPRINT_PLAN.md          # Sprint milestones, verification gates, & release roadmap
models/
  signal_classifier.pkl     # Trained 5-class classifier + .sha256 integrity sidecar
  dl_forecaster.pth         # Trained trajectory checkpoint + .sha256 integrity sidecar
  training_metrics.json     # Offline training & walk-forward CV summary
scripts/
  train.py                  # Multi-market v4_context training, walk-forward CV, & --promote-only-if-better CLI
  benchmark_models.py       # Controlled parity + full-history multi-market CPU vs neural/4GB VRAM benchmark
  evaluate_and_update.py    # Dual-horizon outcome settlement & gated self-learning update CLI
  eval_ocr.py               # Automated OCR accuracy benchmark & threshold gate
src/
  config.py                 # Centralized paths, v1..v4 schemas, exchange UTC cutoffs, & annualization
  data/
    fetcher.py              # Full-history yfinance ingestion, split-safe cache, currency/shortName metadata
    indicators.py           # 35+ engineered columns (v1_raw, v2_stationary, v3_regime, v4_context)
    anomaly_detector.py     # Strictly causal price/gap/volume shock features & shock summaries
    news_engine.py          # Free multi-source RSS/yfinance ingestion & FinancialLexiconScorer
  storage/
    memory_store.py         # Thread-safe SQLite WAL store (news, predictions, outcomes, model_updates)
  models/
    _integrity.py           # Shared SHA-256 sidecar writer & constant-time verifier
    bilstm_arch.py          # PyTorch BiLSTM + Temporal Self-Attention nn.Module
    signal_classifier.py    # HistGB / XGBoost / RF 5-class classifier (+ multi-asset & triple-barrier)
    forecaster.py           # BiLSTM + MC Dropout / QuantileGB / RF trajectory forecaster (+ BDay stepping)
    rl_agent.py             # Gymnasium-compatible TradingEnvironment & offline DQNTradingAgent
    consensus.py            # Classifier/trajectory consensus gate & bounded news adjustment
    self_learning.py        # PredictionEvaluator & SelfLearningPipeline (gates + atomic .bak rollback)
  vision/
    ocr_engine.py           # Watchlist-aware global TradingView OCR & honest fallback
  backtester/
    metrics.py              # Sharpe, Sortino, MDD, Win Rate, Profit Factor, equity curve, slippage
    accuracy.py             # RMSE, safe MAPE, Directional Accuracy
    walk_forward.py         # Expanding-window chronological walk-forward CV & multi-ticker aggregator
  ui/
    theme.py                # Light Sage-Ivory Gradio theme, ribbon backdrop, & empty-state figure
    icons.py                # Inline SVG icon & consensus badge renderers
    charts.py               # 3-subplot Plotly chart, Equity Curve, multi-currency Risk Card
tests/                      # Offline unit, integration, E2E UI, & acceptance tests (tmp_path isolated)
pyproject.toml              # pytest & ruff configuration, CPU-first core dependencies, optional extras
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

### 2. Install Lightweight CPU-First Dependencies
```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
```
*(Optional extras in `pyproject.toml`: `.[gboost]` for `xgboost`/`lightgbm`, `.[nlp]` for `vaderSentiment`/`transformers`, and `.[hf]` for Hugging Face ZeroGPU `spaces`.)*

### 3. Train, Benchmark & Run Self-Learning CLIs
```bash
# Multi-market full-history v4_context training with promotion gate
python scripts/train.py --tickers BTC-USD,AAPL,MSFT,RELIANCE.NS,SAP.DE --period max --interval 1d --schema v4_context --clf-backend hist_gb --forecaster-backend quantile_gb --device cpu --promote-only-if-better

# Controlled CPU vs Neural/4GB-VRAM benchmark (parity + full-history multi-market)
python scripts/benchmark_models.py --tickers BTC-USD,AAPL,MSFT,RELIANCE.NS,AZN.L,7203.T,SAP.DE --period max

# Settle due predictions in SQLite MemoryStore & run gated self-learning update
python scripts/evaluate_and_update.py --db data/stockpred.db
```
Saves `models/signal_classifier.pkl`, `models/dl_forecaster.pth` (and optional `models/rl_dqn_agent.pth`), matching `.sha256` sidecars, and `models/training_metrics.json`. Use `--schema v1_raw`, `v2_stationary`, or `v3_regime` for earlier feature sets, `--period auto` for interval-aware lookback (`1wk` → `10y`, `1mo` → `max`), or `--folds` to adjust walk-forward CV splits.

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

All tests are offline and isolate saved artifacts using `tmp_path` so local `models/` checkpoints and `data/stockpred.db` are never modified.

---

## 📋 Research, Architecture & Planning Documentation

- [Research & Architecture Report](docs/RESEARCH_AND_ARCHITECTURE.md) — Open-source model/library evaluations, hyperparameter recommendations, free news vs causal shock trade-offs, controlled multi-market benchmark results, CPU vs RTX 3050 4GB VRAM decision gate, and self-learning architecture.
- [BMAD Impact Audit](docs/bmad/IMPACT_AUDIT.md) — Business, Mission, Architecture, and Delivery impact audit across all 6 project areas.
- [PRD & Target Architecture](docs/bmad/ARCHITECTURE_AND_PRD.md) — Production-readiness requirements, end-to-end dataflow, feature schemas, and security/integrity contracts.
- [Agile Product Backlog](docs/agile/BACKLOG.md) — WSJF-prioritized epics and user stories.
- [Sprint Plan & Roadmap](docs/agile/SPRINT_PLAN.md) — Milestone breakdown, verification gates, and release readiness checklist.

---

## 📄 License
Licensed under the MIT License — see [LICENSE](LICENSE).
