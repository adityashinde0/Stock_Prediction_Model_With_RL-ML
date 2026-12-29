"""
Controlled CPU vs. Neural/4GB-VRAM Model Benchmark CLI

Runs both:
  (a) Apples-to-Apples Parity Run vs. models/training_metrics.json
      (BTC-USD, 2y, 3 splits, close execution, slippage=0.0, fee=0.001)
  (b) Full-History Multi-Market Suite
      (period="max", 5 splits, next_open execution, slippage=0.0005, fee=0.001)

Compares CPU Tabular (hist_gb, random_forest, quantile_gb, lightgbm if installed)
vs. Neural / GPU candidates (BiLSTM+Attention, compact GRU sequence classifier,
DQNTradingAgent) with 4GB VRAM guards (batch_size <= 32, hidden_size <= 64),
measuring OOS accuracy, balanced accuracy, Sharpe ratio, directional hit rate,
profit factor, wall-clock runtime, and peak memory/VRAM, then evaluates the
conditional GPU decision gate (SPEC.md §3.4).

Examples:
    python scripts/benchmark_models.py --dry-run --output data/benchmark_dry_run.json
    python scripts/benchmark_models.py --tickers BTC-USD,AAPL,RELIANCE.NS,AZN.L,7203.T,SAP.DE --period max
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.backtester.metrics import StrategyBacktester  # noqa: E402
from src.backtester.walk_forward import (  # noqa: E402
    WalkForwardValidator,
    aggregate_multi_ticker_walk_forward,
)
from src.config import (  # noqa: E402
    DATA_DIR,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_V3,
    FEATURE_SCHEMA_V4,
    MODELS_DIR,
    get_feature_cols,
)
from src.data.fetcher import MarketDataFetcher  # noqa: E402
from src.data.indicators import TechnicalIndicatorEngine  # noqa: E402
from src.models.bilstm_arch import TORCH_AVAILABLE  # noqa: E402
from src.models.forecaster import PriceTrajectoryForecaster  # noqa: E402
from src.models.rl_agent import DQNTradingAgent  # noqa: E402
from src.models.signal_classifier import SignalClassifier  # noqa: E402

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

try:
    import lightgbm as lgb  # type: ignore

    LIGHTGBM_AVAILABLE = True
except ImportError:
    lgb = None
    LIGHTGBM_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("BenchmarkCLI")

DEFAULT_MULTI_MARKET_TICKERS = [
    "BTC-USD",
    "AAPL",
    "MSFT",
    "RELIANCE.NS",
    "AZN.L",
    "7203.T",
    "SAP.DE",
]


def _sanitize_json(obj: Any) -> Any:
    if type(obj).__module__ == "numpy" and hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _resolve_torch_device(requested: str = "auto") -> str:
    if not TORCH_AVAILABLE:
        return "cpu"
    req = str(requested or "auto").strip().lower()
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    if req == "auto" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _make_synthetic_ohlcv(seed: int = 42, periods: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=periods, freq="B")
    prices = 100.0 + np.cumsum(rng.normal(0.05, 1.2, periods))
    prices = np.maximum(prices, 10.0)
    return pd.DataFrame(
        {
            "Open": prices - 0.4,
            "High": prices + 1.3,
            "Low": prices - 1.3,
            "Close": prices + 0.4,
            "Adj Close": prices + 0.4,
            "Volume": rng.integers(200_000, 4_000_000, periods),
        },
        index=dates,
    )


def _measure_block(fn: Any, device: str = "cpu") -> Tuple[Any, float, float, float]:
    """Runs ``fn()`` while measuring wall-clock seconds, peak Python MB, and peak CUDA MB."""
    use_cuda = TORCH_AVAILABLE and device == "cuda" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    started_trace = not tracemalloc.is_tracing()
    if started_trace:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn()
    finally:
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if started_trace:
            tracemalloc.stop()
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            if use_cuda
            else 0.0
        )
        if use_cuda:
            torch.cuda.empty_cache()
    return res, round(elapsed, 3), round(peak_bytes / (1024.0 * 1024.0), 2), round(peak_vram_mb, 2)


if TORCH_AVAILABLE:

    class _CompactGRUClassifier(nn.Module):
        """Compact 4GB-VRAM-safe GRU 5-class sequence classifier (hidden_size <= 64)."""

        def __init__(self, n_features: int, hidden_size: int = 48, n_classes: int = 5) -> None:
            super().__init__()
            h = min(64, max(8, int(hidden_size)))
            self.gru = nn.GRU(n_features, h, num_layers=1, batch_first=True)
            self.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(h, n_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.gru(x)
            return self.head(out[:, -1, :])


def _run_gru_walk_forward(
    df: pd.DataFrame,
    feature_schema: str,
    n_splits: int = 3,
    forward_periods: int = 5,
    execution: str = "next_open",
    slippage: float = 0.0005,
    fee: float = 0.001,
    ticker: str = "",
    interval: str = "1d",
    device: str = "cpu",
    max_epochs: int = 12,
) -> Dict[str, Any]:
    """Benchmarks a compact GRU sequence classifier under the exact same purged splits."""
    if not TORCH_AVAILABLE:
        return {"status": "unavailable", "reason": "PyTorch not installed"}

    work = df.sort_index() if not df.index.is_monotonic_increasing else df
    feature_cols = get_feature_cols(feature_schema)
    seq_len = 20
    n = len(work)
    min_train = max(40, int(n * 0.45))
    remaining = n - min_train
    fold_size = remaining // n_splits
    if fold_size < seq_len + 5 or min_train - forward_periods < seq_len + 15:
        return {"status": "skipped_insufficient_rows"}

    torch_dev = torch.device(_resolve_torch_device(device))
    fold_sharpes: List[float] = []
    fold_hits: List[float] = []
    fold_accs: List[float] = []
    fold_bal_accs: List[float] = []
    fold_pfs: List[float] = []

    for fold_idx in range(n_splits):
        train_end = min_train + fold_idx * fold_size
        test_end = n if fold_idx == n_splits - 1 else train_end + fold_size
        safe_train_end = train_end - forward_periods

        train_df = work.iloc[:safe_train_end].copy()
        test_df = work.iloc[train_end:test_end].copy()

        y_train_ser = SignalClassifier.compute_triple_barrier_labels(
            train_df, forward_periods=forward_periods
        ).dropna()
        y_test_ser = SignalClassifier.compute_triple_barrier_labels(
            test_df, forward_periods=forward_periods
        ).dropna()
        if len(y_train_ser) <= seq_len + 5 or len(y_test_ser) <= 2:
            continue

        train_aligned = train_df.loc[y_train_ser.index]
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(train_aligned[feature_cols].to_numpy(dtype=np.float32))
        y_tr_vals = y_train_ser.to_numpy(dtype=np.int64)

        X_tr_seq, y_tr_seq = [], []
        for i in range(seq_len, len(X_tr_scaled)):
            X_tr_seq.append(X_tr_scaled[i - seq_len : i])
            y_tr_seq.append(y_tr_vals[i - 1])
        if len(X_tr_seq) < 8:
            continue

        X_te_context = pd.concat([train_df.iloc[-seq_len:], test_df], axis=0)
        X_te_scaled = scaler.transform(X_te_context[feature_cols].to_numpy(dtype=np.float32))
        X_te_seq = np.array(
            [X_te_scaled[i : i + seq_len] for i in range(len(test_df))],
            dtype=np.float32,
        )

        torch.manual_seed(42 + fold_idx)
        model = _CompactGRUClassifier(n_features=len(feature_cols), hidden_size=48).to(torch_dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        loader = DataLoader(
            TensorDataset(torch.from_numpy(np.array(X_tr_seq)), torch.from_numpy(np.array(y_tr_seq))),
            batch_size=32,
            shuffle=True,
        )
        model.train()
        for _ in range(max_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(torch_dev), yb.to(torch_dev)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        preds_list = []
        with torch.no_grad():
            for start in range(0, len(X_te_seq), 32):
                xb = torch.from_numpy(X_te_seq[start : start + 32]).to(torch_dev)
                preds_list.append(torch.argmax(model(xb), dim=1).cpu().numpy())
        pred_sigs = np.concatenate(preds_list, axis=0)

        eval_df = test_df.copy()
        eval_df["Signal"] = pred_sigs
        bt = StrategyBacktester(fee=fee, slippage=slippage, execution=execution).run_backtest(
            eval_df, signal_column="Signal", interval=interval, ticker=ticker
        )
        fold_sharpes.append(float(bt["sharpe_ratio"]))
        if math.isfinite(float(bt["profit_factor"])):
            fold_pfs.append(float(bt["profit_factor"]))

        common_idx = y_test_ser.index
        y_true_sub = y_test_ser.loc[common_idx].to_numpy(dtype=int)
        y_pred_sub = eval_df.loc[common_idx, "Signal"].to_numpy(dtype=int)
        fold_accs.append(float(accuracy_score(y_true_sub, y_pred_sub)))
        fold_bal_accs.append(float(balanced_accuracy_score(y_true_sub, y_pred_sub)))

        fwd = eval_df["Adj Close"].shift(-forward_periods) / eval_df["Adj Close"] - 1.0
        valid = fwd.notna()
        sigs = eval_df.loc[valid, "Signal"]
        rets = fwd.loc[valid]
        active = sigs != 2
        if active.any():
            hits = (sigs[active].isin([3, 4]) & (rets[active] > 0)) | (
                sigs[active].isin([0, 1]) & (rets[active] < 0)
            )
            fold_hits.append(float(hits.mean()) * 100.0)

    if not fold_sharpes:
        return {"status": "skipped_insufficient_rows"}

    return {
        "status": "ok",
        "summary": {
            "n_splits": len(fold_sharpes),
            "mean_sharpe_ratio": round(float(np.mean(fold_sharpes)), 2),
            "mean_directional_hit_rate_pct": round(float(np.mean(fold_hits)), 2) if fold_hits else None,
            "oos_accuracy": round(float(np.mean(fold_accs)), 4) if fold_accs else None,
            "oos_balanced_accuracy": round(float(np.mean(fold_bal_accs)), 4) if fold_bal_accs else None,
            "combined_oos_metrics": {
                "profit_factor": round(float(np.mean(fold_pfs)), 2) if fold_pfs else None,
            },
        },
    }


def _run_lightgbm_walk_forward(
    df: pd.DataFrame,
    feature_schema: str,
    n_splits: int = 3,
    forward_periods: int = 5,
    execution: str = "next_open",
    slippage: float = 0.0005,
    fee: float = 0.001,
    ticker: str = "",
    interval: str = "1d",
) -> Dict[str, Any]:
    if not LIGHTGBM_AVAILABLE:
        return {"status": "not_installed", "installed": False}

    work = df.sort_index() if not df.index.is_monotonic_increasing else df
    feature_cols = get_feature_cols(feature_schema)
    n = len(work)
    min_train = max(30, int(n * 0.45))
    fold_size = (n - min_train) // n_splits
    if fold_size < 10 or min_train - 2 * forward_periods < 20:
        return {"status": "skipped_insufficient_rows", "installed": True}

    fold_sharpes, fold_hits, fold_pfs, fold_accs = [], [], [], []
    for fold_idx in range(n_splits):
        train_end = min_train + fold_idx * fold_size
        test_end = n if fold_idx == n_splits - 1 else train_end + fold_size
        train_df = work.iloc[: train_end - forward_periods].copy()
        test_df = work.iloc[train_end:test_end].copy()

        y_tr = SignalClassifier.compute_triple_barrier_labels(train_df, forward_periods=forward_periods).dropna()
        if len(y_tr) < 20:
            continue
        X_tr = train_df.loc[y_tr.index, feature_cols]
        clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=1, verbose=-1
        )
        clf.fit(X_tr, y_tr.astype(int))
        preds = clf.predict(test_df[feature_cols])

        eval_df = test_df.copy()
        eval_df["Signal"] = preds.astype(int)
        bt = StrategyBacktester(fee=fee, slippage=slippage, execution=execution).run_backtest(
            eval_df, signal_column="Signal", interval=interval, ticker=ticker
        )
        fold_sharpes.append(float(bt["sharpe_ratio"]))
        if math.isfinite(float(bt["profit_factor"])):
            fold_pfs.append(float(bt["profit_factor"]))

        y_te = SignalClassifier.compute_triple_barrier_labels(test_df, forward_periods=forward_periods).dropna()
        if not y_te.empty:
            fold_accs.append(float(accuracy_score(y_te.astype(int), eval_df.loc[y_te.index, "Signal"])))

        fwd = eval_df["Adj Close"].shift(-forward_periods) / eval_df["Adj Close"] - 1.0
        valid = fwd.notna()
        sigs, rets = eval_df.loc[valid, "Signal"], fwd.loc[valid]
        active = sigs != 2
        if active.any():
            hits = (sigs[active].isin([3, 4]) & (rets[active] > 0)) | (
                sigs[active].isin([0, 1]) & (rets[active] < 0)
            )
            fold_hits.append(float(hits.mean()) * 100.0)

    if not fold_sharpes:
        return {"status": "skipped_insufficient_rows", "installed": True}
    return {
        "status": "ok",
        "installed": True,
        "summary": {
            "n_splits": len(fold_sharpes),
            "mean_sharpe_ratio": round(float(np.mean(fold_sharpes)), 2),
            "mean_directional_hit_rate_pct": round(float(np.mean(fold_hits)), 2) if fold_hits else None,
            "oos_accuracy": round(float(np.mean(fold_accs)), 4) if fold_accs else None,
            "combined_oos_metrics": {
                "profit_factor": round(float(np.mean(fold_pfs)), 2) if fold_pfs else None,
            },
        },
    }


def evaluate_gpu_decision_gate(
    cpu_results: Dict[str, Dict[str, Any]],
    neural_results: Dict[str, Dict[str, Any]],
    sharpe_margin: float = 0.15,
    hit_rate_margin_pct: float = 2.0,
) -> Dict[str, Any]:
    """
    Applies the explicit conditional GPU decision gate (SPEC.md §3.4):
      GPU/neural wins ONLY if:
        mean_wf_sharpe >= best_cpu_gbdt_sharpe + 0.15
        AND mean_dir_hit_rate >= best_cpu_gbdt_hit_rate + 2.0%
    """
    best_cpu_name = None
    best_cpu_sharpe = float("-inf")
    best_cpu_hit = 0.0

    for name, res in (cpu_results or {}).items():
        sh = res.get("mean_sharpe_across_tickers")
        if sh is None:
            sh = res.get("mean_sharpe_ratio")
        hr = res.get("mean_directional_hit_rate_pct")
        if sh is not None and math.isfinite(float(sh)) and float(sh) > best_cpu_sharpe:
            best_cpu_sharpe = float(sh)
            best_cpu_name = name
            best_cpu_hit = float(hr) if hr is not None and math.isfinite(float(hr)) else 0.0

    best_neural_name = None
    best_neural_sharpe = float("-inf")
    best_neural_hit = None

    for name, res in (neural_results or {}).items():
        sh = res.get("mean_sharpe_across_tickers")
        if sh is None:
            sh = res.get("mean_sharpe_ratio")
        hr = res.get("mean_directional_hit_rate_pct")
        if sh is not None and math.isfinite(float(sh)) and float(sh) > best_neural_sharpe:
            best_neural_sharpe = float(sh)
            best_neural_name = name
            best_neural_hit = float(hr) if hr is not None and math.isfinite(float(hr)) else None

    if best_cpu_name is None or best_neural_name is None:
        return {
            "gpu_gate_passed": False,
            "decision": "KEEP_CPU_ONLY",
            "reason": "insufficient_cpu_or_neural_metrics",
            "best_cpu_model": best_cpu_name,
            "best_neural_model": best_neural_name,
        }

    sharpe_delta = best_neural_sharpe - best_cpu_sharpe
    hit_delta = (
        (best_neural_hit - best_cpu_hit)
        if best_neural_hit is not None
        else float("-inf")
    )
    passed = (sharpe_delta >= sharpe_margin) and (hit_delta >= hit_rate_margin_pct)

    return {
        "gpu_gate_passed": bool(passed),
        "decision": "USE_GPU_NEURAL" if passed else "KEEP_CPU_ONLY",
        "best_cpu_model": best_cpu_name,
        "best_cpu_sharpe": round(best_cpu_sharpe, 4),
        "best_cpu_hit_rate_pct": round(best_cpu_hit, 2),
        "best_neural_model": best_neural_name,
        "best_neural_sharpe": round(best_neural_sharpe, 4),
        "best_neural_hit_rate_pct": round(best_neural_hit, 2) if best_neural_hit is not None else None,
        "sharpe_delta": round(sharpe_delta, 4),
        "hit_rate_delta_pct": round(hit_delta, 2) if math.isfinite(hit_delta) else None,
        "required_sharpe_margin": sharpe_margin,
        "required_hit_rate_margin_pct": hit_rate_margin_pct,
    }


def run_parity_benchmark(
    btc_df: pd.DataFrame,
    baseline_metrics_path: Optional[Path] = MODELS_DIR / "training_metrics.json",
    schema: str = FEATURE_SCHEMA_V2,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    (a) Apples-to-Apples Parity Run vs. models/training_metrics.json:
        BTC-USD, 2y, 3 splits, execution='close', slippage=0.0, fee=0.001.
    """
    baseline_saved: Optional[Dict[str, Any]] = None
    if baseline_metrics_path and Path(baseline_metrics_path).is_file():
        try:
            baseline_saved = json.loads(Path(baseline_metrics_path).read_text(encoding="utf-8"))
        except Exception:
            baseline_saved = None

    models_out: Dict[str, Any] = {}
    for backend_name, labeling in (("random_forest", "quantile"), ("hist_gb", "triple_barrier")):
        def _run_clf() -> Dict[str, Any]:
            clf = SignalClassifier(
                feature_schema=schema,
                labeling_mode=labeling,
                backend=backend_name,
                calibrate=(backend_name == "hist_gb"),
            )
            cls_res = clf.train(btc_df, forward_periods=5, ticker="BTC-USD", interval="1d", save=False)
            wf = WalkForwardValidator(
                n_splits=3,
                feature_schema=schema,
                forward_periods=5,
                slippage=0.0,
                fee=0.001,
                execution="close",
                labeling_mode=labeling,
                calibrate=(backend_name == "hist_gb"),
                clf_backend=backend_name,
            ).run(btc_df, ticker="BTC-USD", interval="1d", raise_on_insufficient_rows=False)
            return {"cls": cls_res["metadata"], "wf": wf["summary"]}

        res, sec, ram_mb, vram_mb = _measure_block(_run_clf, device="cpu")
        wf_sum = res["wf"]
        models_out[backend_name] = {
            "oos_accuracy": res["cls"].get("oos_accuracy"),
            "oos_balanced_accuracy": res["cls"].get("oos_balanced_accuracy"),
            "mean_sharpe_ratio": wf_sum.get("mean_sharpe_ratio"),
            "mean_directional_hit_rate_pct": wf_sum.get("mean_directional_hit_rate_pct"),
            "profit_factor": (wf_sum.get("combined_oos_metrics") or {}).get("profit_factor"),
            "runtime_sec": sec,
            "peak_ram_mb": ram_mb,
            "peak_vram_mb": vram_mb,
        }

    # Compact GRU parity run
    gru_res, g_sec, g_ram, g_vram = _measure_block(
        lambda: _run_gru_walk_forward(
            btc_df,
            feature_schema=schema,
            n_splits=3,
            forward_periods=5,
            execution="close",
            slippage=0.0,
            fee=0.001,
            ticker="BTC-USD",
            device=device,
            max_epochs=6,
        ),
        device=device,
    )
    if gru_res.get("status") == "ok":
        gs = gru_res["summary"]
        models_out["gru_compact"] = {
            "oos_accuracy": gs.get("oos_accuracy"),
            "oos_balanced_accuracy": gs.get("oos_balanced_accuracy"),
            "mean_sharpe_ratio": gs.get("mean_sharpe_ratio"),
            "mean_directional_hit_rate_pct": gs.get("mean_directional_hit_rate_pct"),
            "profit_factor": (gs.get("combined_oos_metrics") or {}).get("profit_factor"),
            "runtime_sec": g_sec,
            "peak_ram_mb": g_ram,
            "peak_vram_mb": g_vram,
        }

    saved_wf = (baseline_saved or {}).get("walk_forward", {})
    return {
        "protocol": {
            "ticker": "BTC-USD",
            "period": "2y",
            "n_splits": 3,
            "execution": "close",
            "slippage": 0.0,
            "fee": 0.001,
            "schema": schema,
        },
        "saved_baseline_2026_12_24": {
            "oos_accuracy": (baseline_saved or {}).get("classifier", {}).get("oos_accuracy"),
            "mean_sharpe_ratio": saved_wf.get("mean_sharpe_ratio"),
            "mean_directional_hit_rate_pct": saved_wf.get("mean_directional_hit_rate_pct"),
            "profit_factor": (saved_wf.get("combined_oos_metrics") or {}).get("profit_factor"),
        }
        if baseline_saved
        else None,
        "models": models_out,
    }


def run_multi_market_benchmark(
    frames_by_ticker: Dict[str, pd.DataFrame],
    schema: str = FEATURE_SCHEMA_V4,
    n_splits: int = 5,
    device: str = "cpu",
    max_dl_epochs: int = 8,
    rl_episodes: int = 5,
    forecast_horizon: int = 14,
) -> Dict[str, Any]:
    """
    (b) Full-History Multi-Market Suite (next_open, slippage=0.0005, fee=0.001):
        Compares CPU tabular (hist_gb, random_forest, quantile_gb, lightgbm if installed)
        vs. Neural / GPU candidates (bilstm, compact gru, rl_dqn).
    """
    cpu_models: Dict[str, Any] = {}
    neural_models: Dict[str, Any] = {}

    for backend_name, labeling in (("hist_gb", "triple_barrier"), ("random_forest", "triple_barrier")):
        def _run_tabular() -> Dict[str, Any]:
            per_ticker: Dict[str, Dict[str, Any]] = {}
            accs, bal_accs = [], []
            for sym, df in frames_by_ticker.items():
                clf = SignalClassifier(
                    feature_schema=schema,
                    labeling_mode=labeling,
                    backend=backend_name,
                    calibrate=True,
                )
                tr_meta = clf.train(df, forward_periods=5, ticker=sym, interval="1d", save=False)["metadata"]
                if tr_meta.get("oos_accuracy") is not None:
                    accs.append(float(tr_meta["oos_accuracy"]))
                if tr_meta.get("oos_balanced_accuracy") is not None:
                    bal_accs.append(float(tr_meta["oos_balanced_accuracy"]))

                wf = WalkForwardValidator(
                    n_splits=n_splits,
                    feature_schema=schema,
                    forward_periods=5,
                    slippage=0.0005,
                    fee=0.001,
                    execution="next_open",
                    labeling_mode=labeling,
                    calibrate=True,
                    clf_backend=backend_name,
                ).run(df, ticker=sym, interval="1d", raise_on_insufficient_rows=False)
                per_ticker[sym] = wf
            agg = aggregate_multi_ticker_walk_forward(per_ticker)
            agg["mean_oos_accuracy"] = round(float(np.mean(accs)), 4) if accs else None
            agg["mean_oos_balanced_accuracy"] = round(float(np.mean(bal_accs)), 4) if bal_accs else None
            return agg

        agg, sec, ram_mb, vram_mb = _measure_block(_run_tabular, device="cpu")
        agg["runtime_sec"] = sec
        agg["peak_ram_mb"] = ram_mb
        agg["peak_vram_mb"] = vram_mb
        cpu_models[backend_name] = agg

    if LIGHTGBM_AVAILABLE:
        def _run_lgb() -> Dict[str, Any]:
            per_ticker = {
                sym: _run_lightgbm_walk_forward(
                    df,
                    feature_schema=schema,
                    n_splits=n_splits,
                    execution="next_open",
                    slippage=0.0005,
                    fee=0.001,
                    ticker=sym,
                )
                for sym, df in frames_by_ticker.items()
            }
            return aggregate_multi_ticker_walk_forward(per_ticker)

        lgb_agg, l_sec, l_ram, l_vram = _measure_block(_run_lgb, device="cpu")
        lgb_agg.update({"installed": True, "runtime_sec": l_sec, "peak_ram_mb": l_ram, "peak_vram_mb": l_vram})
        cpu_models["lightgbm"] = lgb_agg
    else:
        cpu_models["lightgbm"] = {"installed": False, "status": "not_installed"}

    # CPU Forecaster: quantile_gb
    def _run_qgb() -> Dict[str, Any]:
        rmses, das = [], []
        for sym, df in frames_by_ticker.items():
            split = int(len(df) * 0.8)
            if split < 40 or (len(df) - split) < (forecast_horizon + 4):
                continue
            fc = PriceTrajectoryForecaster(
                forecast_horizon=forecast_horizon, feature_schema=schema, backend="quantile_gb", device="cpu"
            )
            fc.train(df.iloc[:split], ticker=sym, interval="1d", save=False)
            ev = fc.evaluate_on_df(df.iloc[split:])
            if ev.get("rmse") is not None:
                rmses.append(float(ev["rmse"]))
            if ev.get("directional_accuracy_pct") is not None:
                das.append(float(ev["directional_accuracy_pct"]))
        return {
            "mean_holdout_rmse": round(float(np.mean(rmses)), 6) if rmses else None,
            "mean_directional_accuracy_pct": round(float(np.mean(das)), 2) if das else None,
            "tickers_evaluated": len(rmses),
        }

    qgb_res, q_sec, q_ram, q_vram = _measure_block(_run_qgb, device="cpu")
    qgb_res.update({"runtime_sec": q_sec, "peak_ram_mb": q_ram, "peak_vram_mb": q_vram})
    cpu_models["quantile_gb"] = qgb_res

    # Neural Candidate 1: Compact GRU sequence classifier
    def _run_gru() -> Dict[str, Any]:
        per_ticker = {
            sym: _run_gru_walk_forward(
                df,
                feature_schema=schema,
                n_splits=n_splits,
                execution="next_open",
                slippage=0.0005,
                fee=0.001,
                ticker=sym,
                device=device,
                max_epochs=max_dl_epochs,
            )
            for sym, df in frames_by_ticker.items()
        }
        return aggregate_multi_ticker_walk_forward(per_ticker)

    gru_agg, g_sec, g_ram, g_vram = _measure_block(_run_gru, device=device)
    gru_agg.update({"runtime_sec": g_sec, "peak_ram_mb": g_ram, "peak_vram_mb": g_vram})
    neural_models["gru_compact"] = gru_agg

    # Neural Candidate 2: BiLSTM + Attention forecaster (4GB VRAM safe)
    def _run_bilstm() -> Dict[str, Any]:
        rmses, das = [], []
        for sym, df in frames_by_ticker.items():
            split = int(len(df) * 0.8)
            if split < 90 or (len(df) - split) < (forecast_horizon + 4):
                continue
            fc = PriceTrajectoryForecaster(
                forecast_horizon=forecast_horizon, feature_schema=schema, backend="dl", device=device
            )
            fc.MAX_EPOCHS = max_dl_epochs
            fc.train(df.iloc[:split], ticker=sym, interval="1d", save=False)
            ev = fc.evaluate_on_df(df.iloc[split:])
            if ev.get("rmse") is not None:
                rmses.append(float(ev["rmse"]))
            if ev.get("directional_accuracy_pct") is not None:
                das.append(float(ev["directional_accuracy_pct"]))
        return {
            "mean_holdout_rmse": round(float(np.mean(rmses)), 6) if rmses else None,
            "mean_directional_accuracy_pct": round(float(np.mean(das)), 2) if das else None,
            "tickers_evaluated": len(rmses),
        }

    bilstm_res, b_sec, b_ram, b_vram = _measure_block(_run_bilstm, device=device)
    bilstm_res.update({"runtime_sec": b_sec, "peak_ram_mb": b_ram, "peak_vram_mb": b_vram})
    neural_models["bilstm_attention"] = bilstm_res

    # Neural Candidate 3: DQNTradingAgent (RL)
    def _run_rl() -> Dict[str, Any]:
        sharpes, pfs = [], []
        for sym, df in frames_by_ticker.items():
            split = int(len(df) * 0.8)
            if split < 40 or (len(df) - split) < 10:
                continue
            agent = DQNTradingAgent(feature_schema=schema, device=device)
            agent.train(df.iloc[:split], episodes=rl_episodes, ticker=sym, interval="1d", save=False)
            ev = agent.evaluate_on_df(df.iloc[split:], interval="1d", ticker=sym)
            sharpes.append(float(ev["sharpe_ratio"]))
            if math.isfinite(float(ev["profit_factor"])):
                pfs.append(float(ev["profit_factor"]))
        return {
            "mean_sharpe_across_tickers": round(float(np.mean(sharpes)), 2) if sharpes else None,
            "median_sharpe_across_tickers": round(float(np.median(sharpes)), 2) if sharpes else None,
            "mean_profit_factor": round(float(np.mean(pfs)), 2) if pfs else None,
            "tickers_evaluated": len(sharpes),
        }

    rl_res, r_sec, r_ram, r_vram = _measure_block(_run_rl, device=device)
    rl_res.update({"runtime_sec": r_sec, "peak_ram_mb": r_ram, "peak_vram_mb": r_vram})
    neural_models["rl_dqn"] = rl_res

    gpu_gate = evaluate_gpu_decision_gate(
        cpu_results={k: v for k, v in cpu_models.items() if k in ("hist_gb", "random_forest", "lightgbm")},
        neural_results=neural_models,
    )

    return {
        "protocol": {
            "tickers": list(frames_by_ticker.keys()),
            "n_splits": n_splits,
            "execution": "next_open",
            "slippage": 0.0005,
            "fee": 0.001,
            "schema": schema,
            "device": _resolve_torch_device(device),
        },
        "cpu_tabular": cpu_models,
        "neural_gpu": neural_models,
        "gpu_decision_gate": gpu_gate,
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Controlled CPU vs. Neural/GPU Model Benchmark (Parity + Full-History Multi-Market)."
    )
    parser.add_argument(
        "--tickers",
        default=",".join(DEFAULT_MULTI_MARKET_TICKERS),
        help="Comma-separated ticker list for multi-market suite.",
    )
    parser.add_argument(
        "--period",
        default="max",
        help="Lookback period for multi-market suite (default: max).",
    )
    parser.add_argument("--interval", default="1d", help="Bar interval (default: 1d).")
    parser.add_argument(
        "--schema",
        choices=[FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4],
        default=FEATURE_SCHEMA_V4,
        help="Feature schema for multi-market suite (default: v4_context).",
    )
    parser.add_argument("--folds", type=int, default=5, help="Multi-market walk-forward folds.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device for PyTorch models (falls back to cpu when CUDA unavailable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "benchmark_report.json",
        help="Path to save structured JSON benchmark report.",
    )
    parser.add_argument("--skip-parity", action="store_true", help="Skip BTC-USD 2y parity run.")
    parser.add_argument("--skip-multi-market", action="store_true", help="Skip multi-market suite.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic synthetic OHLCV datasets instead of network fetches.",
    )
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    eff_device = _resolve_torch_device(args.device)
    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "torch_available": TORCH_AVAILABLE,
            "cuda_available": bool(TORCH_AVAILABLE and torch.cuda.is_available()),
            "resolved_device": eff_device,
            "lightgbm_available": LIGHTGBM_AVAILABLE,
        },
    }

    if not args.skip_parity:
        if args.dry_run:
            raw_btc = _make_synthetic_ohlcv(seed=101, periods=285)
        else:
            raw_btc = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="2y", interval="1d")
        if not raw_btc.empty:
            proc_btc = TechnicalIndicatorEngine.add_all_indicators(
                raw_btc, interval="1d", ticker="BTC-USD", adaptive_warmup=True
            )
            if not proc_btc.empty:
                report["parity_run"] = run_parity_benchmark(
                    proc_btc,
                    baseline_metrics_path=MODELS_DIR / "training_metrics.json",
                    schema=FEATURE_SCHEMA_V2,
                    device=eff_device,
                )

    if not args.skip_multi_market:
        frames: Dict[str, pd.DataFrame] = {}
        for idx, sym in enumerate(tickers):
            if args.dry_run:
                raw_df = _make_synthetic_ohlcv(seed=200 + idx, periods=285)
            elif str(args.period).strip().lower() == "max":
                raw_df = MarketDataFetcher.fetch_full_history(
                    ticker=sym, interval=args.interval, use_disk_cache=True
                )
            else:
                raw_df = MarketDataFetcher.fetch_data(
                    ticker=sym, period=args.period, interval=args.interval
                )
            if raw_df is None or raw_df.empty:
                continue
            proc_df = TechnicalIndicatorEngine.add_all_indicators(
                raw_df, interval=args.interval, ticker=sym, adaptive_warmup=True
            )
            if not proc_df.empty:
                frames[sym] = proc_df

        if frames:
            report["multi_market_suite"] = run_multi_market_benchmark(
                frames,
                schema=args.schema,
                n_splits=args.folds if not args.dry_run else min(2, args.folds),
                device=eff_device,
                max_dl_epochs=2 if args.dry_run else 10,
                rl_episodes=2 if args.dry_run else 6,
                forecast_horizon=3 if args.dry_run else 14,
            )

    sanitized = _sanitize_json(report)
    serialized = json.dumps(sanitized, indent=2, default=str, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    logger.info(f"Benchmark report written to {args.output}")
    print(serialized)
    return sanitized


if __name__ == "__main__":
    main()
