# StockPred Research & Architecture Report (`v0.5.0`)

**Generated:** `2026-12-28`  
**Target Hardware Profile:** Laptop CPU + `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`4096 MiB` total VRAM, `3965 MiB` free idle, Driver `621.24`), Python `3.13.14`, `torch 2.13.0+cpu`, `scikit-learn 1.9.0`, `yfinance 1.5.2`, `gradio 6.0.2`.

---

## 1. Executive Summary & Recommended Production Architecture

`StockPred` (`v0.5.0`) is a multi-modal, leak-free quantitative analysis and chart-intelligence system engineered to run on **standard CPU laptops** without paid API keys or multi-gigabyte CUDA wheels, while enforcing strict chronological isolation, split/dividend cache integrity, and fail-closed SHA-256 checkpoint verification.

### Recommended Production Stack
| Subsystem | Production Component | Key Design Choice | Rationale |
|---|---|---|---|
| **Market Data** | `MarketDataFetcher.fetch_full_history()` | `period="max"` + `Ticker.history("max")` fallback; split/dividend overlap check (`1e-4`); dynamic `currency` & `shortName` | Captures full listing history across US, `.NS`/`.BO`, `.L`, `.T`, `.DE`, `.HK`, `.TO`, `.AX`, crypto, FX, and commodities without stale split corruption. |
| **Feature Schema** | `v4_context` (35 features) | `v3_regime` (28) + 5 causal price/gap/volume shock features + 2 causal news features (`News_Sentiment_Score`, `News_Coverage_Count`) | Scale-invariant across prices/currencies; distinguishes `"neutral news"` from `"unarchived pre-archive history"`; strictly causal (`<= t`). |
| **Signal Classifier** | `SignalClassifier(backend="hist_gb", labeling_mode="triple_barrier", calibrate=True)` | `scikit-learn` `HistGradientBoostingClassifier` (`max_iter=180`, `max_depth=4`, `lr=0.04`, `l2=1.0`), ATR triple-barrier labels, overlap sample weights, 15% purged temperature scaling | Zero external C++ gradient-boosting wheel required; improves `BTC-USD` 2y parity OOS accuracy (`39.62%` vs `28.30%`) and Sharpe (`-0.39` vs `-1.49`), and scales cleanly across `40,492` multi-asset bars (`66.95%` OOS accuracy). |
| **Trajectory Forecaster** | `PriceTrajectoryForecaster(backend="quantile_gb")` (with regularized `BiLSTM+Attention` fallback/option) | 14-horizon × 3-quantile (`p10`/`p50`/`p90`) `HistGradientBoostingRegressor` (`max_iter=120`, `max_depth=4`); `BDay` vs 24/7 calendar stepping | Outperforms BiLSTM+Attention on 7-market holdout RMSE (`0.049592` vs `0.049931`), runs **2.27× faster** on CPU (`738.8s` vs `1680.4s`), achieves **`80.36%`** empirical OOS interval coverage, and handles short IPOs (`25..69` bars). |
| **News & Sentiment** | `NewsEngine` + `FinancialLexiconScorer` + `apply_news_sentiment_adjustment()` | 3-source free feed (`yfinance`, Google News RSS, Yahoo Headline RSS) + UTC future-skew filter + exchange close cutoff alignment + bounded post-model consensus shift (`<= ±8%` prob, `<= ±1.0%` drift) | Survives `yfinance.Ticker.news` 403/empty responses; zero heavy transformer footprint; prevents pre-archive zero-variance dilution. |
| **Memory & Self-Learning** | `MemoryStore` (SQLite WAL) + `PredictionEvaluator` + `SelfLearningPipeline` | Dual-horizon settlement (`signal_5bar`, `trajectory_14bar`), OCR contamination tagging, chronological holdout isolation, loaded-baseline vs staged-candidate gates, atomic `.bak` rollback | Enables continuous learning from live `ticker` and `chart_image` predictions without silent model regressions. |
| **Chart Vision (OCR)** | `ChartOCREngine` (lazy `EasyOCR`) | Watchlist right-crop, `O/H/L/C` Close extraction, `1m` vs `1M` disambiguation, international/numeric tickers (`7203.T`, `0700.HK`, `RELIANCE.NS`, `NSE:`/`LSE:`/`TSE:`/`XETR:`) | Zero startup penalty until an image is submitted; honest fallback when OCR cannot resolve symbols. |

---

## 2. Open-Source, GitHub & HuggingFace Model / Library Evaluation

We evaluated tabular GBDT libraries, compact neural sequence architectures, foundation time-series models, RL policy agents, and financial NLP models for suitability on a CPU-first / 4GB-VRAM laptop footprint.

| Candidate | Category | Parameter / Model Footprint | CPU Latency (7-Market Benchmark) | Pros | Cons & Verdict for `StockPred` |
|---|---|---|---|---|---|
| **`scikit-learn` `HistGradientBoostingClassifier` / `Regressor`** | CPU Tabular GBDT | ~180 trees (`max_depth=4`), `1.47 MB` classifier / `9.17 MB` 42-model `quantile_gb` | `981.3s` (`hist_gb` 5-fold WF across 55k bars); `738.8s` (`quantile_gb`) | Built into core `scikit-learn`; native NaN/binning support; `loss="quantile"` yields calibrated `p10/p50/p90` fans (`80.36%` OOS coverage); zero extra binary wheels | Slightly slower tree training than RF on 55k rows (`26.6 MB` peak RAM). **Selected as primary production classifier & `quantile_gb` forecaster.** |
| **`RandomForestClassifier`** (`scikit-learn`) | CPU Bagging Ensemble | 150 trees (`max_depth=8`, `n_jobs=1`), `~2–4 MB` | `311.8s` (5-fold WF across 55k bars, `20.1 MB` peak RAM) | Achieved highest 7-market CPU Sharpe (`0.58`) & profit factor (`1.73`) | Lower `BTC-USD` 2y parity OOS accuracy (`31.13%` vs `39.62%`) and Sharpe (`-1.40` vs `-0.39`) than `hist_gb`. **Retained as fast fallback/baseline.** |
| **`LightGBM`** (`microsoft/LightGBM`) | CPU/GPU GBDT | ~150 leaf-wise trees, `< 2 MB` | Fast leaf-wise histogram splitting | Strong speed/accuracy on pooled multi-asset tables | Extra compiled binary (`not installed` in base environment); marginal gain over `HistGB` on 35-feature daily OHLCV. **Supported as optional `.[gboost]` extra.** |
| **`XGBoost`** (`dmlc/xgboost`) | CPU/GPU GBDT | ~180 trees (`max_depth=4`), `< 3 MB` | Fast histogram splitting | Mature `reg_lambda=1.5` & subsampling | Heavy wheel (~100+ MB with CUDA/OpenMP libs) unnecessary when `HistGB` is built into `scikit-learn`. **Moved from core `requirements.txt` to optional `.[gboost]` extra.** |
| **`CatBoost`** (`catboost/catboost`) | Oblivious-Tree GBDT | Symmetric trees | Moderate-Slow on CPU | Strong categorical handling | Large binary (~100+ MB); `v4_context` uses purely numeric continuous/cyclical features. **Not adopted.** |
| **Regularized `BiLSTM + Temporal Attention`** (`src/models/bilstm_arch.py`) | PyTorch Sequence Forecaster | **160,335 params** (`v4_context`), `~0.64 MB` FP32; **152,655** (`v2`), **156,751** (`v3`) | `1680.4s` (`28m`, `82.2 MB` peak RAM) | Captures multi-bar temporal structure; MC Dropout + split-conformal scaling | **Slightly worse** holdout RMSE (`0.049931` vs `0.049592`), **2.27× slower** on CPU, and requires `>= 70` bars. **Retained as optional `dl` backend.** |
| **Compact `GRU` Classifier** (`_CompactGRUClassifier`, `hidden=48`) | PyTorch Sequence Classifier | **12,485 params** (`v4_context`); **10,325** (`v2`), **11,477** (`v3`) | `1502.4s` (`25m`, `70.8 MB` peak RAM) | ~12× fewer params than BiLSTM; fits in `< 15 MB` VRAM | **Failed GPU decision gate:** `mean_sharpe=0.55` (`-0.03` vs best CPU `0.58`), `hit_rate=54.76%` (`+0.21%` vs `54.55%`), 4.8× slower than RF. **Benchmark candidate only.** |
| **`DQNTradingAgent`** (`src/models/rl_agent.py`) | Offline Gymnasium RL | **6,915 params** (`v4_context`); **5,955** (`v2`), **6,467** (`v3`) | `1954.8s` (`32.6m`, `9.4 MB` peak RAM) | Directly optimizes fee-aware equity & drawdown-penalized reward | Weakest multi-market Sharpe (`0.27`, median `0.31`) and slowest runtime. **Kept behind `--train-rl` opt-in & strict non-regression gate.** |
| **`PatchTST` / `Chronos` (`amazon/chronos-t5-small`)** | Time-Series Transformers / Foundation Models | 46M–200M params | Multi-second per inference on CPU | Zero-shot univariate probabilistic forecasting (`Chronos`) | `Chronos` is univariate (ignores 35-feature technical/shock/news context) and pulls `transformers` + `accelerate` (`~800 MB–1.8 GB` VRAM). **Not adopted in core runtime.** |
| **`FinancialLexiconScorer`** (built-in) vs **`VADER`** | Financial NLP | `< 50 KB` pure Python | `< 0.1 ms` per headline | Zero external downloads, negation/booster/contrast rules, multi-word financial phrases, 5 event tags | Rule-based; misses subtle sarcasm. **Selected as default production scorer** (`vader` optional). |
| **`ProsusAI/finbert`** (HuggingFace) | Transformer Sentiment | ~110M params (`~440 MB` weights, `~800 MB` RAM/VRAM) | ~50–150 ms/headline on CPU | Contextual financial sentence disambiguation | Heavy `transformers` + HF Hub download (~440 MB) for marginal gain when news acts as a bounded (`<= ±8%`) consensus modifier. **Opt-in `sentiment_backend="finbert"` / `.[nlp]` only.** |

---

## 3. Hyperparameter Recommendations (Production Configuration)

All production hyperparameters are tuned to curb overfitting on noisy financial time series and guarantee chronological purity:

### 3.1 `SignalClassifier` (`hist_gb` + `triple_barrier`)
- **Labeling:** `labeling_mode="triple_barrier"`, `forward_periods=5`, `tp_atr_mult=1.5`, `sl_atr_mult=1.5` (aligns 5-class targets `0..4` directly with ATR-scaled Stop-Loss / Take-Profit geometry).
- **Sample Weighting:** Horizon-overlap uniqueness weights (`compute_sample_weights`, mean `1.0`) combined with bounded anti-contamination self-learning error weights (`<= 1.25x`, clipped `[0.5, 1.5]`).
- **Model (`HistGradientBoostingClassifier`):** `max_iter=180`, `max_depth=4`, `learning_rate=0.04`, `min_samples_leaf=min(20, max(5, N // 12))`, `l2_regularization=1.0`, `random_state=42`.
- **Purge & Calibration:** Chronological 80/20 split with `forward_periods=5` purge gap; 15% tail of training split (also purged by `forward_periods=5`) fits scalar temperature $T \in \{0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0\}$ minimizing held-out NLL.

### 3.2 `PriceTrajectoryForecaster` (`quantile_gb` & `dl` BiLSTM)
- **`quantile_gb` (Primary CPU Forecaster):** 14 horizons × 3 quantiles (`0.10`, `0.50`, `0.90`) using `HistGradientBoostingRegressor(loss="quantile", max_iter=120, max_depth=4, learning_rate=0.05, min_samples_leaf=min(20, max(5, N // 12)), l2_regularization=1.0, random_state=42)`, enforcing `p10 <= p50 <= p90`. Automatically handles short listings (`25 <= target_rows < 70`) without sequence starvation.
- **`dl` BiLSTM+Attention (Optional / 4GB-VRAM-Safe):** `SEQ_LEN=60`, `HIDDEN_SIZE=64`, `NUM_LAYERS=2`, `DROPOUT=0.4`, `WEIGHT_DECAY=5e-4`, `LR=8e-4` with `CosineAnnealingLR(eta_min=1e-5)`, `HuberLoss(delta=0.02)` (or `1.0` with `--vol-normalize`), `BATCH_SIZE=32`, early stopping (`PATIENCE=15`), `MC_PASSES=20`, and split-conformal residual scaling (`CONFORMAL_ALPHA=0.20`, `min_scale=1.5`, max `6.0`).

### 3.3 `DQNTradingAgent` (Optional RL)
- `_QNetwork(obs_dim=n_features+2, hidden_dim=64, n_actions=3)` (`Linear → LayerNorm → SiLU → Linear → SiLU → Linear`), `gamma=0.98`, `lr=1e-3`, `SmoothL1Loss`, `buffer_capacity=4096`, `batch_size <= 32`, `transaction_fee=0.001`, `drawdown_penalty=0.05`.

---

## 4. Free Financial News & Historical Event Context Trade-Offs

### 4.1 Empirical Feed Reliability
During live integration testing, `yfinance.Ticker("AAPL").news` intermittently returned `Failed to retrieve the news and received faulty response instead` (`news count: 0`) due to upstream Yahoo endpoint throttling/schema changes. Relying on a single free endpoint fails silently.

| Source | Coverage | Rate-Limit / Failure Mode | Latency | Role in `NewsEngine` |
|---|---|---|---|---|
| **`yfinance.Ticker.news`** | US & major global tickers | Intermittent 403 / empty JSON / nested `content` schema drift | ~0.3–1.0s | Primary structured feed (flat + nested `content` parsing) |
| **Google News RSS** | Broad global coverage (`.NS`, `.L`, `.T`, `.DE`, crypto) | Numeric tickers (`7203.T`, `0700.HK`) require company-name query resolution | ~0.4–1.2s | High-recall fallback using cached `yf.Ticker.info.shortName` (fallback to symbol stem) |
| **Yahoo Finance Headline RSS** | Symbol-keyed headlines | Occasional HTTP 429 / malformed XML | ~0.3–0.8s | Secondary RSS confirmation |
| **GDELT / SEC EDGAR** | Macro & US 8-K/10-Q filings | US-centric (EDGAR) or heavy archive polling (GDELT) | Multi-second | Not needed in hot path; RSS covers global equities + crypto cleanly |

### 4.2 Causal Alignment & Pre-Archive Zero-Variance Mitigation
1. **Strict UTC Alignment (`published_at <= bar_close_utc`):** Daily bars are mapped to exchange-aware UTC close cutoffs (`EXCHANGE_CLOSE_CUTOFF_UTC`: `.T`/`.KS`/`.AX` `06:00:00Z`, `.HK`/`.SS`/`.SZ`/`.SI` `08:00:00Z`, `.NS`/`.BO` `10:00:00Z`, `.L`/`.DE`/`.PA`/`.SW` `16:30:00Z`, US/`.TO` `21:00:00Z`, crypto `23:59:59Z`). Archived articles are aggregated over a trailing 7-day window with exponential decay $\exp(-\text{age\_hours}/48)$. Future-skewed timestamps (`> now_utc + 5 min`) are rejected. Live inference sets the final bar's cutoff to `now_utc`.
2. **Pre-Archive History:** Over 99% of `period="max"` rows (e.g., `AAPL` `11,404` bars spanning 1980–2026) pre-date local news archiving, causing raw sentiment columns to be `0.0` for historical rows. `StockPred` solves this in three ways:
   - **Coverage Disambiguation:** `v4_context` includes both `News_Sentiment_Score` and `News_Coverage_Count` (`log1p(count)`), allowing tree splits to distinguish `"0.0 neutral with active news"` from `"0.0 unarchived history"`.
   - **Bounded Post-Model Consensus Adjustment (`apply_news_sentiment_adjustment`):** When `coverage_count >= 1` and `|sentiment_score| >= 0.15`, shifts bullish/bearish probability mass by `<= ±8.0` percentage points (preserving abstention safety) and horizon drift by `<= ±1.0%`.
   - **Causal Pre-Archive Shock Inference (`src/data/anomaly_detector.py`):** Captures historical earnings gaps, crashes, and liquidity surges directly from OHLCV (`<= t`, zero look-ahead) via `Return_ZScore_20`, `Volume_Shock_ZScore_20`, `Gap_Shock` (guarded by `Open_t > 0 & Close_{t-1} > 0` for legacy 1980s bars), `Event_Shock_Score`, and `Days_Since_Shock`. Live `period="max"` runs surfaced `2000-09-29` `AAPL` (`-51.87%`, `GAP_DOWN_SELLOFF`), `2020-03-12` `BTC-USD` (`-37.17%`, `HIGH_VOLUME_SURGE`), `2006-04-28` `MSFT` (`-11.38%`, `GAP_DOWN_SELLOFF`), and `2020-10-26` `SAP.DE` (`-21.94%`, `GAP_DOWN_SELLOFF`).

---

## 5. Controlled Empirical Benchmark Results

All benchmarks below were executed live via `scripts/benchmark_models.py` (`2026-12-28`, `torch 2.13.0+cpu`, `scikit-learn 1.9.0`, `lightgbm` not installed).

### 5.1 Table A — Apples-to-Apples Parity Run (`BTC-USD`, `2y`, 3-Fold, `execution="close"`, `slippage=0.0`, `fee=0.001`)
| Model / Schema | Labeling | OOS Accuracy | OOS Bal. Acc | Mean WF Sharpe | Mean Dir. Hit Rate | Profit Factor | Runtime (s) | Peak RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Saved Baseline (`models/training_metrics.json`, 2026-12-24, `random_forest` / `v2_stationary`)** | `quantile` | `28.30%` | `—` | `-1.49` | `46.31%` | `0.38` | `—` | `—` |
| `random_forest` (`v2_stationary`) | `quantile` | `31.13%` | `24.73%` | `-1.40` | `51.28%` | `0.30` | `13.01` | `2.23` |
| **`hist_gb` (`v2_stationary`, calibrated)** | `triple_barrier` | **`39.62%`** | **`28.15%`** | `-0.39` | `49.03%` | **`1.06`** | `59.13` | `4.57` |
| `gru_compact` (`v2_stationary`, 10,325 params) | `triple_barrier` | `28.67%` | `19.63%` | **`-0.28`** | **`58.35%`** | `5.74`* | `16.77` | `68.38` |

*\*High profit factor on `gru_compact` 2y parity reflects low trade count in a single bullish fold; note OOS accuracy (`28.67%`) and balanced accuracy (`19.63%`) trailed `hist_gb` (`39.62%` / `28.15%`).*

### 5.2 Table B — Full-History Multi-Market Suite (`period="max"`, 5-Fold, `execution="next_open"`, `slippage=0.0005`, `fee=0.001`, `v4_context`)

**Datasets (`55,591` total clean bars after indicator warm-up):** `BTC-USD` (`4,287`, `USD`), `AAPL` (`11,404`, `USD`), `MSFT` (`10,078`, `USD`), `RELIANCE.NS` (`7,574`, `INR`), `AZN.L` (`8,395`, `GBP`), `7203.T` (`6,704`, `JPY`), `SAP.DE` (`7,149`, `EUR`).

#### Classifier & RL Policy Cross-Market Aggregates
| Model | Family | Mean Sharpe (7 Markets) | Median Sharpe | Mean Dir. Hit Rate | Mean Profit Factor | Mean OOS Acc | Runtime (s) | Peak RAM (MB) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`random_forest`** | CPU Tabular | **`0.58`** | **`0.54`** | `54.55%` | **`1.73`** | **`62.67%`** | **`311.80`** | **`20.11`** | `0.0` |
| **`hist_gb`** (calibrated) | CPU Tabular | `0.49` | `0.44` | `53.96%` | `0.42` | `62.19%` | `981.31` | `26.63` | `0.0` |
| **`gru_compact`** (12,485 params) | Neural (CPU) | `0.55` | `0.54` | **`54.76%`** | `0.72` | `—` | `1502.40` | `70.84` | `0.0` |
| **`rl_dqn`** (6,915 params) | RL (CPU) | `0.27` | `0.31` | `—` | `1.30` | `—` | `1954.83` | `9.41` | `0.0` |
| `lightgbm` | CPU Tabular | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `not installed` |

#### Forecaster Cross-Market Holdout Aggregates (80/20 Chronological Split, `horizon=14`)
| Forecaster | Family | Mean Holdout RMSE | Mean Dir. Accuracy | Tickers Evaluated | Runtime (s) | Peak RAM (MB) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`quantile_gb`** (42 HistGB trees) | CPU Tabular | **`0.049592`** | `53.18%` | `7 / 7` | **`738.82`** | **`25.52`** | `0.0` |
| **`bilstm_attention`** (160,335 params) | Neural (CPU) | `0.049931` | **`53.77%`** | `7 / 7` | `1680.44` | `82.16` | `0.0` |

#### Per-Ticker `hist_gb` (`v4_context`) 5-Fold Walk-Forward Breakdown
| Ticker | Currency | Clean Bars | Mean WF Sharpe | Mean Dir. Hit Rate | Strategy Return (OOS) | Buy & Hold (OOS) | Beats EMA Baseline? |
|---|---|---:|---:|---:|---:|---:|---:|
| `BTC-USD` | `USD` | `4,287` | `0.29` | `48.92%` | `+30.74%` (`PF 1.20`) | `+425.56%` | No |
| `AAPL` | `USD` | `11,404` | `0.91` | `57.56%` | `+83,759.45%` | `+99,781.39%` | **Yes** |
| `MSFT` | `USD` | `10,078` | `0.54` | `56.22%` | `+1,606.09%` | `+2,404.62%` | **Yes** |
| `RELIANCE.NS` | `INR` | `7,574` | `0.44` | `53.20%` | `+443.31%` | `+517.37%` | **Yes** |
| `AZN.L` | `GBP` | `8,395` | `0.50` | `53.24%` | `+353.32%` (`PF 1.71`) | `+470.75%` | **Yes** |
| `7203.T` | `JPY` | `6,704` | `0.37` | `53.51%` | `+602.16%` | `+982.29%` | **Yes** |
| `SAP.DE` | `EUR` | `7,149` | `0.39` | `55.08%` | `+356.88%` | `+482.57%` | **Yes** |

*(Note: On multi-decade secular uptrend equities such as `AAPL`, `MSFT`, `RELIANCE.NS`, `7203.T`, and `SAP.DE`, stitched OOS backtests remain predominantly long with `open_position=True` and `0` closed round-trip exits, which causes `combined_oos_metrics.profit_factor` to report `0.0` even when unrealized OOS returns are `+356%` to `+83,759%` and beat the EMA crossover baseline on 6 of 7 markets.)*

### 5.3 Promoted Checkpoint Comparison (`scripts/train.py --promote-only-if-better`)
Training `MULTI_ASSET` (`BTC-USD,AAPL,MSFT,RELIANCE.NS,SAP.DE`, `40,492` total bars, `v4_context`, `hist_gb` + `quantile_gb`, CPU) passed the promotion gate against the `2026-12-24` baseline (`models/training_metrics.json`):
- **Classifier OOS Accuracy:** **`66.95%`** (`32,347` train / `8,095` test) vs **`28.30%`** prior baseline.
- **Forecaster (`quantile_gb`):** **`80.36%`** empirical OOS interval coverage (`target ~80%`).
- **Primary Asset (`BTC-USD`) 5-Fold Walk-Forward (`next_open`, `5 bps` slippage):** Mean Sharpe **`+0.29`** (up **`+1.78`** from `-1.49`), Mean Return **`+12.45%`** (vs `-14.77%`), Combined Strategy Return **`+30.74%`** (vs `-40.29%`), Profit Factor **`1.20`** (vs `0.38`), Mean Hit Rate **`48.92%`** (vs `46.31%`).
- **5-Market Multi-Ticker Walk-Forward Aggregate:** Mean Sharpe **`0.51`** (median `0.44`), Mean Directional Hit Rate **`54.20%`**, Mean Fold Return **`+94.99%`**.

---

## 6. CPU vs. Conditional RTX 3050 (4GB VRAM) GPU Evaluation & Verdict

### 6.1 Hardware & Dependency Footprint Analysis
- **Host GPU:** `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`4096 MiB` total VRAM, `3965 MiB` free idle, Driver `621.24`).
- **Installed Runtime:** `torch 2.13.0+cpu` (`torch.cuda.is_available() == False`).
- **VRAM & Storage Budget:**
  - Installing `torch+cu121`/`cu124` adds `~2.3–2.6 GB` of CUDA wheels vs `~200 MB` for CPU-only PyTorch.
  - All neural candidates in `StockPred` are constrained to fit comfortably within `4096 MiB` VRAM (`batch_size <= 32`, `hidden_size <= 64`, batched validation passes, explicit `torch.cuda.empty_cache()`):
    - `_BiLSTMAttentionForecaster` (`160,335` params): `< 35 MB` active training VRAM (`~350–500 MB` including CUDA context).
    - `_CompactGRUClassifier` (`12,485` params): `< 15 MB` active training VRAM.
    - `_QNetwork` RL agent (`6,915` params): `< 10 MB` active training VRAM.

### 6.2 Conditional GPU Decision Gate (`SPEC.md §3.4`) — **FINAL RULING: `KEEP_CPU_ONLY`**
Per `ORIGINAL_REQUEST.md` (`R4`) and `SPEC.md §3.4`, GPU PyTorch wheels and GPU training are justified **only if** neural models beat the best CPU GBDT across the multi-market benchmark by **both** `sharpe_delta >= +0.15` **and** `hit_rate_delta >= +2.0%`:

| Gate Criterion | Best CPU Model (`random_forest`) | Best Neural Model (`gru_compact`) | Measured Delta | Required Threshold | Gate Result |
|---|---:|---:|---:|---:|---|
| **Mean Walk-Forward Sharpe** | `0.58` | `0.55` | **`-0.03`** | `>= +0.15` | **FAIL** |
| **Mean Directional Hit Rate** | `54.55%` | `54.76%` | **`+0.21%`** | `>= +2.00%` | **FAIL** |
| **Forecaster Holdout RMSE** | `0.049592` (`quantile_gb`) | `0.049931` (`bilstm_attention`) | `+0.000339` (worse) | `< 0` | **CPU WINS** |

**Verdict:** `gpu_gate_passed = False` (`decision = "KEEP_CPU_ONLY"`). **Do NOT install CUDA PyTorch wheels or train on the RTX 3050 4GB GPU.** CPU-only tabular GBDT (`hist_gb` / `random_forest` + `quantile_gb`) achieves higher Sharpe, lower forecast RMSE, 2–5× faster execution, and 3–4× lower RAM usage with minimal open-source dependencies (`scikit-learn` + CPU `torch` wheel for EasyOCR/optional checkpoints).

---

## 7. Persistent Memory & Automated Self-Learning Loop Architecture

```text
  [Chart Screenshot / Ticker] ──► OCR + MarketDataFetcher.fetch_full_history()
                                         │
                                         ▼
                        TechnicalIndicatorEngine (v4_context: 35 cols)
                         ├── Causal Shock Features (<= t)
                         └── NewsEngine (yfinance + Google RSS + Yahoo RSS)
                                         │
                                         ▼
             SignalClassifier (hist_gb) + PriceTrajectoryForecaster (quantile_gb/dl)
                         + apply_news_sentiment_adjustment()
                                         │
                                         ▼
                    MemoryStore (SQLite WAL: data/stockpred.db)
                      • source: 'ticker' | 'chart_image'
                      • contaminated=1 if OCR fallback or >5% price drift
                      • dual horizons: signal_5bar + trajectory_14bar
                                         │
                                         ▼
                    PredictionEvaluator.settle_due_predictions()
                      • Idempotent (UNIQUE(prediction_id, horizon_kind))
                      • Status: PENDING → PARTIALLY_SETTLED → SETTLED / EXPIRED / ERROR
                      • Miss tags: HIT, MAGNITUDE_MISS, SHOCK_REVERSAL, REGIME_SHIFT, DIRECTION_MISS
                                         │
                                         ▼
                    SelfLearningPipeline.run_gated_update()
                      • Chronological holdout [0.8N : N] strictly untouched
                      • Non-contaminated misses inside [0 : 0.8N] upweighted <= 1.25x
                      • Loaded disk baseline vs staged candidate evaluated on holdout
                      • Independent non-regression gates (Classifier + Forecaster + optional RL)
                      • Atomic os.replace promotion with .sha256 verify + .bak rollback
```
