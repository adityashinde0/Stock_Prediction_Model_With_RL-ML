"""
Offline Training & Walk-Forward Evaluation CLI for Stock Vision Predictor.

Examples:
    python scripts/train.py --ticker BTC-USD --period 2y --interval 1d --schema v2_stationary
    python scripts/train.py --tickers BTC-USD,AAPL,MSFT,EURUSD=X --interval 1d --schema v2_stationary
    python scripts/train.py --ticker BTC-USD --interval 1d --train-rl --rl-episodes 15
"""

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.backtester.walk_forward import WalkForwardValidator  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_TICKER,
    DEFAULT_TIMEFRAME,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    MODELS_DIR,
    get_recommended_period,
)
from src.data.fetcher import MarketDataFetcher  # noqa: E402
from src.data.indicators import TechnicalIndicatorEngine  # noqa: E402
from src.models.forecaster import PriceTrajectoryForecaster  # noqa: E402
from src.models.rl_agent import DQNTradingAgent, benchmark_rl_vs_classifier  # noqa: E402
from src.models.signal_classifier import SignalClassifier  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TrainCLI")


def _sanitize_json(obj: Any) -> Any:
    """Recursively converts numpy scalars and replaces inf/nan floats with None."""
    if type(obj).__module__ == "numpy" and hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _parse_tickers(ticker: str, tickers_csv: str) -> List[str]:
    """Resolves either a comma-separated --tickers list or single --ticker."""
    if tickers_csv and tickers_csv.strip():
        parsed = [t.strip().upper() for t in tickers_csv.split(",") if t.strip()]
        seen: set[str] = set()
        unique: List[str] = []
        for sym in parsed:
            if sym not in seen:
                seen.add(sym)
                unique.append(sym)
        if unique:
            return unique
    return [str(ticker).strip().upper() or DEFAULT_TICKER]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SignalClassifier, PriceTrajectoryForecaster, and optional RL agent."
    )
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Single yfinance ticker symbol.")
    parser.add_argument(
        "--tickers",
        default="",
        help="Comma-separated ticker list for multi-asset v2_stationary pretraining (e.g. BTC-USD,AAPL,MSFT).",
    )
    parser.add_argument(
        "--period",
        default="auto",
        help="Historical lookback period (e.g. 2y, 5y, 10y, max, or 'auto' for interval-aware default).",
    )
    parser.add_argument("--interval", default=DEFAULT_TIMEFRAME, help="Bar interval (e.g. 1d, 1wk, 1mo).")
    parser.add_argument("--horizon", type=int, default=14, help="Forecast horizon in bars.")
    parser.add_argument("--forward-periods", type=int, default=5, help="Signal lookahead bars.")
    parser.add_argument(
        "--schema",
        choices=[FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2],
        default=FEATURE_SCHEMA_V2,
        help="Feature schema version (default: v2_stationary for cross-asset generalization).",
    )
    parser.add_argument("--folds", type=int, default=3, help="Walk-forward CV fold count.")
    parser.add_argument(
        "--train-rl",
        action="store_true",
        help="Also train and benchmark the offline DQNTradingAgent vs SignalClassifier.",
    )
    parser.add_argument("--rl-episodes", type=int, default=12, help="Training episodes for DQNTradingAgent.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory to write trained checkpoints and training_metrics.json.",
    )
    args = parser.parse_args()

    tickers = _parse_tickers(args.ticker, args.tickers)
    if len(tickers) > 1 and args.schema != FEATURE_SCHEMA_V2:
        raise SystemExit("Multi-asset pretraining requires --schema v2_stationary.")

    effective_period = (
        get_recommended_period(args.interval, default_period="2y")
        if str(args.period).strip().lower() == "auto"
        else args.period
    )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_by_ticker: Dict[str, pd.DataFrame] = {}
    for sym in tickers:
        raw_df = MarketDataFetcher.fetch_data(
            ticker=sym, period=effective_period, interval=args.interval
        )
        if raw_df.empty:
            logger.warning(f"Skipping {sym}: no data returned ({effective_period}/{args.interval}).")
            continue
        proc_df = TechnicalIndicatorEngine.add_all_indicators(
            raw_df, interval=args.interval, ticker=sym
        )
        if proc_df.empty:
            logger.warning(
                f"Skipping {sym}: insufficient bars after indicator warm-up (raw={len(raw_df)}, need >= 200)."
            )
            continue
        frames_by_ticker[sym] = proc_df

    if not frames_by_ticker:
        raise SystemExit(
            f"Failed to prepare usable data for any ticker in {tickers} ({effective_period}/{args.interval})."
        )

    primary_ticker = next(iter(frames_by_ticker))
    primary_df = frames_by_ticker[primary_ticker]
    is_multi_asset = len(frames_by_ticker) > 1
    trained_label = "MULTI_ASSET" if is_multi_asset else primary_ticker

    # Train classifier strictly per asset (multi-asset) or on single asset
    classifier = SignalClassifier(
        model_path=out_dir / "signal_classifier.pkl",
        feature_schema=args.schema,
    )
    if is_multi_asset:
        cls_metrics = classifier.train_multi_asset(
            frames_by_ticker,
            forward_periods=args.forward_periods,
            interval=args.interval,
            save=False,
        )
        total_rows = int(sum(len(df) for df in frames_by_ticker.values()))
    else:
        cls_metrics = classifier.train(
            primary_df,
            forward_periods=args.forward_periods,
            ticker=primary_ticker,
            interval=args.interval,
            save=False,
        )
        total_rows = int(len(primary_df))

    # Expanding-window walk-forward CV on primary asset (strictly chronological, zero leakage)
    wf_validator = WalkForwardValidator(
        n_splits=args.folds,
        feature_schema=args.schema,
        forward_periods=args.forward_periods,
    )
    wf_report = wf_validator.run(primary_df, ticker=primary_ticker, interval=args.interval)

    # Forecaster trains on single contiguous series (primary asset) to prevent cross-asset jump windows
    forecaster = PriceTrajectoryForecaster(
        forecast_horizon=args.horizon,
        model_path=out_dir / "dl_forecaster.pth",
        feature_schema=args.schema,
    )
    fc_metrics = forecaster.train(
        primary_df,
        ticker=primary_ticker,
        interval=args.interval,
        save=False,
    )

    rl_summary: Dict[str, Any] = {}
    rl_agent = None
    if args.train_rl:
        rl_agent = DQNTradingAgent(
            model_path=out_dir / "rl_dqn_agent.pth",
            feature_schema=args.schema,
        )
        rl_meta = rl_agent.train(
            primary_df,
            episodes=args.rl_episodes,
            ticker=primary_ticker,
            interval=args.interval,
            save=False,
        )
        rl_bench = benchmark_rl_vs_classifier(
            primary_df,
            classifier=classifier,
            rl_agent=rl_agent,
            ticker=primary_ticker,
            interval=args.interval,
        )
        rl_summary = {"metadata": rl_meta, "oos_benchmark": rl_bench}

    # Persist checkpoints together only after training succeeds
    classifier.save_model()
    forecaster.save_model()
    if rl_agent is not None:
        rl_agent.save_model()

    summary: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "ticker": trained_label,
        "tickers": list(frames_by_ticker.keys()),
        "primary_ticker": primary_ticker,
        "period": effective_period,
        "interval": args.interval,
        "horizon": args.horizon,
        "feature_schema": args.schema,
        "rows_after_indicators": total_rows,
        "classifier": cls_metrics.get("metadata", {}),
        "forecaster": fc_metrics,
        "walk_forward": wf_report["summary"],
        "walk_forward_folds": wf_report["folds"],
    }
    if rl_summary:
        summary["rl_benchmark"] = rl_summary

    report_path = out_dir / "training_metrics.json"
    serialized = json.dumps(_sanitize_json(summary), indent=2, default=str, allow_nan=False)
    report_path.write_text(serialized, encoding="utf-8")
    logger.info(f"Training report written to {report_path}")
    print(serialized)


if __name__ == "__main__":
    main()
