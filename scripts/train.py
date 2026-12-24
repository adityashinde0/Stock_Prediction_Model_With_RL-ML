"""
Offline Training & Walk-Forward Evaluation CLI for Stock Vision Predictor.

Example:
    python scripts/train.py --ticker BTC-USD --period 2y --interval 1d --schema v2_stationary
"""

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
)
from src.data.fetcher import MarketDataFetcher  # noqa: E402
from src.data.indicators import TechnicalIndicatorEngine  # noqa: E402
from src.models.forecaster import PriceTrajectoryForecaster  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SignalClassifier and PriceTrajectoryForecaster with walk-forward CV."
    )
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="yfinance ticker symbol.")
    parser.add_argument("--period", default="2y", help="Historical lookback period (e.g. 2y, 5y).")
    parser.add_argument("--interval", default=DEFAULT_TIMEFRAME, help="Bar interval (e.g. 1d, 1h).")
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
        "--output-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory to write trained checkpoints and training_metrics.json.",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = MarketDataFetcher.fetch_data(
        ticker=args.ticker, period=args.period, interval=args.interval
    )
    if raw_df.empty:
        raise SystemExit(f"Failed to fetch data for {args.ticker} ({args.period}/{args.interval}).")

    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval=args.interval, ticker=args.ticker
    )
    if processed_df.empty:
        raise SystemExit(
            f"Insufficient bars after indicator warm-up (raw={len(raw_df)}, need >= 200)."
        )

    # Expanding-window walk-forward CV (strictly out-of-sample, zero leakage)
    wf_validator = WalkForwardValidator(
        n_splits=args.folds,
        feature_schema=args.schema,
        forward_periods=args.forward_periods,
    )
    wf_report = wf_validator.run(processed_df, ticker=args.ticker, interval=args.interval)

    classifier = SignalClassifier(
        model_path=out_dir / "signal_classifier.pkl",
        feature_schema=args.schema,
    )
    cls_metrics = classifier.train(
        processed_df,
        forward_periods=args.forward_periods,
        ticker=args.ticker,
        interval=args.interval,
        save=False,
    )

    forecaster = PriceTrajectoryForecaster(
        forecast_horizon=args.horizon,
        model_path=out_dir / "dl_forecaster.pth",
        feature_schema=args.schema,
    )
    fc_metrics = forecaster.train(
        processed_df,
        ticker=args.ticker,
        interval=args.interval,
        save=False,
    )

    # Persist checkpoints together only after both models train successfully
    classifier.save_model()
    forecaster.save_model()

    summary = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "ticker": args.ticker,
        "period": args.period,
        "interval": args.interval,
        "horizon": args.horizon,
        "feature_schema": args.schema,
        "rows_after_indicators": len(processed_df),
        "classifier": cls_metrics.get("metadata", {}),
        "forecaster": fc_metrics,
        "walk_forward": wf_report["summary"],
        "walk_forward_folds": wf_report["folds"],
    }
    report_path = out_dir / "training_metrics.json"
    serialized = json.dumps(_sanitize_json(summary), indent=2, default=str, allow_nan=False)
    report_path.write_text(serialized, encoding="utf-8")
    logger.info(f"Training report written to {report_path}")
    print(serialized)


if __name__ == "__main__":
    main()
