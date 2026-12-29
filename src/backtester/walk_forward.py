"""
Rolling / Expanding Walk-Forward Validator
Evaluates SignalClassifier out-of-sample across multiple chronological folds
with zero train/test leakage, aggregating risk-adjusted KPIs and equity curve.
"""

import logging
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.backtester.metrics import StrategyBacktester
from src.config import FEATURE_SCHEMA_V2
from src.models.signal_classifier import SignalClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WalkForwardValidator")


class WalkForwardValidator:
    """
    Expanding-window chronological walk-forward cross-validation engine.
    """

    def __init__(
        self,
        n_splits: int = 3,
        feature_schema: str = FEATURE_SCHEMA_V2,
        forward_periods: int = 5,
        initial_capital: float = 10000.0,
        fee: float = 0.001,
        slippage: float = 0.0,
        execution: str = "close",
        labeling_mode: str = "quantile",
        calibrate: bool = False,
        min_confidence_pct: float = 0.0,
        min_edge_pct: float = 0.0,
        clf_backend: str = "auto",
    ):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if forward_periods < 1:
            raise ValueError("forward_periods must be at least 1.")
        self.n_splits = n_splits
        self.feature_schema = feature_schema
        self.forward_periods = forward_periods
        self.initial_capital = initial_capital
        self.fee = fee
        self.slippage = slippage
        self.execution = execution
        self.labeling_mode = labeling_mode
        self.calibrate = bool(calibrate)
        self.min_confidence_pct = float(min_confidence_pct)
        self.min_edge_pct = float(min_edge_pct)
        self.clf_backend = clf_backend

    def run(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
        raise_on_insufficient_rows: bool = True,
    ) -> Dict[str, Any]:
        """
        Splits `df` chronologically into `n_splits` expanding train -> OOS test folds.
        Trains a fresh in-memory SignalClassifier (`save=False`) per fold and evaluates
        predicted signals out-of-sample via StrategyBacktester.
        """
        n_rows = 0 if df is None else len(df)
        min_req = max(60, (self.n_splits + 2) * 15)
        if df is None or n_rows < min_req:
            msg = (
                f"Dataset too small ({n_rows} rows) for "
                f"{self.n_splits}-fold walk-forward validation."
            )
            if raise_on_insufficient_rows:
                raise ValueError(msg)
            return self._skipped_result(ticker=ticker, n_rows=n_rows, reason=msg)

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        n = len(df)
        min_train = max(30, int(n * 0.45))
        if min_train - self.forward_periods < 20 or (min_train - 2 * self.forward_periods) < 20:
            msg = (
                f"Insufficient initial training rows ({min_train}) for "
                f"forward_periods={self.forward_periods}: need min_train >= "
                f"{20 + 2 * self.forward_periods} to preserve the purge gap and >= 20 labeled rows."
            )
            if raise_on_insufficient_rows:
                raise ValueError(msg)
            return self._skipped_result(ticker=ticker, n_rows=n_rows, reason=msg)

        remaining = n - min_train
        fold_size = remaining // self.n_splits
        if fold_size < 10:
            msg = (
                f"Each test fold would have only {fold_size} rows; provide more history or reduce n_splits."
            )
            if raise_on_insufficient_rows:
                raise ValueError(msg)
            return self._skipped_result(ticker=ticker, n_rows=n_rows, reason=msg)

        fold_results: List[Dict[str, Any]] = []
        oos_frames: List[pd.DataFrame] = []

        for fold_idx in range(self.n_splits):
            train_end = min_train + fold_idx * fold_size
            test_end = n if fold_idx == self.n_splits - 1 else train_end + fold_size

            # Reserve forward_periods gap at end of train so labels never peek into test
            safe_train_end = train_end - self.forward_periods
            if safe_train_end - self.forward_periods < 20:
                msg = (
                    f"Fold {fold_idx + 1} has insufficient purged training rows "
                    f"({safe_train_end}) for forward_periods={self.forward_periods}."
                )
                if raise_on_insufficient_rows:
                    raise ValueError(msg)
                return self._skipped_result(ticker=ticker, n_rows=n_rows, reason=msg)
            train_df = df.iloc[:safe_train_end].copy()
            test_df = df.iloc[train_end:test_end].copy()

            clf = SignalClassifier(
                feature_schema=self.feature_schema,
                labeling_mode=self.labeling_mode,
                backend=self.clf_backend,
                calibrate=self.calibrate,
                min_confidence_pct=self.min_confidence_pct,
                min_edge_pct=self.min_edge_pct,
            )
            train_metrics = clf.train(
                train_df,
                forward_periods=self.forward_periods,
                ticker=ticker,
                interval=interval,
                save=False,
            )

            test_df["Signal"] = clf.predict_series(test_df)
            oos_frames.append(test_df)

            bt = StrategyBacktester(
                initial_capital=self.initial_capital,
                fee=self.fee,
                slippage=self.slippage,
                execution=self.execution,
            )
            bt_metrics = bt.run_backtest(
                test_df, signal_column="Signal", interval=interval, ticker=ticker
            )

            # 5-bar directional hit rate on non-neutral predicted signals
            fwd = test_df["Adj Close"].shift(-self.forward_periods) / test_df["Adj Close"] - 1.0
            valid = fwd.notna()
            sigs = test_df.loc[valid, "Signal"]
            rets = fwd.loc[valid]
            active = sigs != 2
            hit_rate = None
            if active.any():
                hits = (sigs[active].isin([3, 4]) & (rets[active] > 0)) | (
                    sigs[active].isin([0, 1]) & (rets[active] < 0)
                )
                hit_rate = round(float(hits.mean()) * 100.0, 2)

            fold_results.append(
                {
                    "fold": fold_idx + 1,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    "clf_holdout_acc_pct": round(float(train_metrics["accuracy"]) * 100.0, 2),
                    "directional_hit_rate_pct": hit_rate,
                    **bt_metrics,
                }
            )

        # Combined OOS equity curve across all stitched test folds
        combined_df = pd.concat(oos_frames, axis=0)
        combined_bt = StrategyBacktester(
            initial_capital=self.initial_capital,
            fee=self.fee,
            slippage=self.slippage,
            execution=self.execution,
        )
        combined_metrics, combined_curve = combined_bt.run_backtest(
            combined_df,
            signal_column="Signal",
            interval=interval,
            ticker=ticker,
            return_curve=True,
        )
        ema_baseline = combined_bt.run_ema_crossover_baseline(
            combined_df, interval=interval, ticker=ticker
        )

        valid_hits = [
            f["directional_hit_rate_pct"]
            for f in fold_results
            if f["directional_hit_rate_pct"] is not None
        ]
        summary = {
            "n_splits": self.n_splits,
            "feature_schema": self.feature_schema,
            "labeling_mode": self.labeling_mode,
            "execution": self.execution,
            "slippage": self.slippage,
            "calibrated": self.calibrate,
            "min_confidence_pct": self.min_confidence_pct,
            "mean_sharpe_ratio": round(float(np.mean([f["sharpe_ratio"] for f in fold_results])), 2),
            "mean_return_pct": round(
                float(np.mean([f["strategy_total_return_pct"] for f in fold_results])), 2
            ),
            "mean_max_drawdown_pct": round(
                float(np.mean([f["max_drawdown_pct"] for f in fold_results])), 2
            ),
            "mean_directional_hit_rate_pct": (
                round(float(np.mean(valid_hits)), 2) if valid_hits else None
            ),
            "ema_crossover_return_pct": ema_baseline["strategy_total_return_pct"],
            "ema_crossover_sharpe_ratio": ema_baseline["sharpe_ratio"],
            "beats_buy_and_hold": bool(
                combined_metrics["strategy_total_return_pct"]
                > combined_metrics["benchmark_hold_return_pct"]
            ),
            "beats_ema_baseline": bool(
                combined_metrics["sharpe_ratio"] > ema_baseline["sharpe_ratio"]
            ),
            "combined_oos_metrics": combined_metrics,
        }

        return {
            "status": "ok",
            "summary": summary,
            "folds": fold_results,
            "combined_curve": combined_curve,
        }

    def _skipped_result(self, ticker: str, n_rows: int, reason: str) -> Dict[str, Any]:
        return {
            "status": "skipped_insufficient_rows",
            "ticker": ticker,
            "rows": int(n_rows),
            "reason": reason,
            "summary": {
                "status": "skipped_insufficient_rows",
                "n_splits": 0,
                "feature_schema": self.feature_schema,
                "reason": reason,
            },
            "folds": [],
            "combined_curve": pd.DataFrame(),
        }

    @staticmethod
    def aggregate_multi_ticker_walk_forward(
        per_ticker_results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Aggregates walk-forward results across multiple tickers."""
        return aggregate_multi_ticker_walk_forward(per_ticker_results)


def aggregate_multi_ticker_walk_forward(
    per_ticker_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregates per-ticker walk-forward reports into cross-market metrics:
      - mean_sharpe_across_tickers
      - median_sharpe_across_tickers
      - mean_directional_hit_rate_pct
      - mean_profit_factor
      - mean_return_pct
      - mean_max_drawdown_pct
    Skips tickers with ``status == 'skipped_insufficient_rows'`` safely.
    """
    sharpes: List[float] = []
    hit_rates: List[float] = []
    profit_factors: List[float] = []
    returns_pct: List[float] = []
    drawdowns_pct: List[float] = []
    evaluated: List[str] = []
    skipped: List[str] = []
    per_ticker_summary: Dict[str, Dict[str, Any]] = {}

    for sym, res in (per_ticker_results or {}).items():
        if not isinstance(res, dict) or res.get("status") == "skipped_insufficient_rows":
            skipped.append(sym)
            if isinstance(res, dict):
                per_ticker_summary[sym] = dict(res.get("summary", {"status": "skipped_insufficient_rows"}))
            continue

        summary = res.get("summary") or {}
        if not summary or summary.get("n_splits", 0) == 0:
            skipped.append(sym)
            continue

        evaluated.append(sym)
        per_ticker_summary[sym] = summary

        if summary.get("mean_sharpe_ratio") is not None and math.isfinite(float(summary["mean_sharpe_ratio"])):
            sharpes.append(float(summary["mean_sharpe_ratio"]))
        if summary.get("mean_directional_hit_rate_pct") is not None and math.isfinite(
            float(summary["mean_directional_hit_rate_pct"])
        ):
            hit_rates.append(float(summary["mean_directional_hit_rate_pct"]))
        if summary.get("mean_return_pct") is not None and math.isfinite(float(summary["mean_return_pct"])):
            returns_pct.append(float(summary["mean_return_pct"]))
        if summary.get("mean_max_drawdown_pct") is not None and math.isfinite(
            float(summary["mean_max_drawdown_pct"])
        ):
            drawdowns_pct.append(float(summary["mean_max_drawdown_pct"]))

        pf_raw = (summary.get("combined_oos_metrics") or {}).get("profit_factor")
        if pf_raw is not None and math.isfinite(float(pf_raw)):
            profit_factors.append(float(pf_raw))

    return {
        "tickers_evaluated": evaluated,
        "skipped_tickers": skipped,
        "n_tickers_evaluated": len(evaluated),
        "n_tickers_skipped": len(skipped),
        "mean_sharpe_across_tickers": round(float(np.mean(sharpes)), 2) if sharpes else None,
        "median_sharpe_across_tickers": round(float(np.median(sharpes)), 2) if sharpes else None,
        "mean_directional_hit_rate_pct": round(float(np.mean(hit_rates)), 2) if hit_rates else None,
        "mean_profit_factor": round(float(np.mean(profit_factors)), 2) if profit_factors else None,
        "mean_return_pct": round(float(np.mean(returns_pct)), 2) if returns_pct else None,
        "mean_max_drawdown_pct": round(float(np.mean(drawdowns_pct)), 2) if drawdowns_pct else None,
        "per_ticker_summary": per_ticker_summary,
    }
