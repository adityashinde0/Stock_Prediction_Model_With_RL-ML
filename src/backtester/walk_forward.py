"""
Rolling / Expanding Walk-Forward Validator
Evaluates SignalClassifier out-of-sample across multiple chronological folds
with zero train/test leakage, aggregating risk-adjusted KPIs and equity curve.
"""

import logging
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

    def run(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
    ) -> Dict[str, Any]:
        """
        Splits `df` chronologically into `n_splits` expanding train -> OOS test folds.
        Trains a fresh in-memory SignalClassifier (`save=False`) per fold and evaluates
        predicted signals out-of-sample via StrategyBacktester.
        """
        if df is None or len(df) < max(60, (self.n_splits + 2) * 15):
            raise ValueError(
                f"Dataset too small ({0 if df is None else len(df)} rows) for "
                f"{self.n_splits}-fold walk-forward validation."
            )

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        n = len(df)
        min_train = max(30, int(n * 0.45))
        if min_train - self.forward_periods < 20 or (min_train - 2 * self.forward_periods) < 20:
            raise ValueError(
                f"Insufficient initial training rows ({min_train}) for "
                f"forward_periods={self.forward_periods}: need min_train >= "
                f"{20 + 2 * self.forward_periods} to preserve the purge gap and >= 20 labeled rows."
            )

        remaining = n - min_train
        fold_size = remaining // self.n_splits
        if fold_size < 10:
            raise ValueError(
                f"Each test fold would have only {fold_size} rows; provide more history or reduce n_splits."
            )

        fold_results: List[Dict[str, Any]] = []
        oos_frames: List[pd.DataFrame] = []

        for fold_idx in range(self.n_splits):
            train_end = min_train + fold_idx * fold_size
            test_end = n if fold_idx == self.n_splits - 1 else train_end + fold_size

            # Reserve forward_periods gap at end of train so labels never peek into test
            safe_train_end = train_end - self.forward_periods
            if safe_train_end - self.forward_periods < 20:
                raise ValueError(
                    f"Fold {fold_idx + 1} has insufficient purged training rows "
                    f"({safe_train_end}) for forward_periods={self.forward_periods}."
                )
            train_df = df.iloc[:safe_train_end].copy()
            test_df = df.iloc[train_end:test_end].copy()

            clf = SignalClassifier(feature_schema=self.feature_schema)
            train_metrics = clf.train(
                train_df,
                forward_periods=self.forward_periods,
                ticker=ticker,
                interval=interval,
                save=False,
            )

            test_df["Signal"] = clf.predict_series(test_df)
            oos_frames.append(test_df)

            bt = StrategyBacktester(initial_capital=self.initial_capital, fee=self.fee)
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
        combined_bt = StrategyBacktester(initial_capital=self.initial_capital, fee=self.fee)
        combined_metrics, combined_curve = combined_bt.run_backtest(
            combined_df,
            signal_column="Signal",
            interval=interval,
            ticker=ticker,
            return_curve=True,
        )

        valid_hits = [
            f["directional_hit_rate_pct"]
            for f in fold_results
            if f["directional_hit_rate_pct"] is not None
        ]
        summary = {
            "n_splits": self.n_splits,
            "feature_schema": self.feature_schema,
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
            "combined_oos_metrics": combined_metrics,
        }

        return {
            "summary": summary,
            "folds": fold_results,
            "combined_curve": combined_curve,
        }
