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
from typing import Any, Dict, List, Optional

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.backtester.walk_forward import (  # noqa: E402
    WalkForwardValidator,
    aggregate_multi_ticker_walk_forward,
)
from src.config import (  # noqa: E402
    DEFAULT_TICKER,
    DEFAULT_TIMEFRAME,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2,
    FEATURE_SCHEMA_V3,
    FEATURE_SCHEMA_V4,
    MODELS_DIR,
    SQLITE_DB_PATH,
    get_full_history_period,
    get_recommended_period,
)
from src.data.anomaly_detector import summarize_historical_shocks  # noqa: E402
from src.data.fetcher import MarketDataFetcher  # noqa: E402
from src.data.indicators import TechnicalIndicatorEngine  # noqa: E402
from src.data.news_engine import NewsEngine  # noqa: E402
from src.models.forecaster import PriceTrajectoryForecaster  # noqa: E402
from src.models.rl_agent import DQNTradingAgent, benchmark_rl_vs_classifier  # noqa: E402
from src.models.signal_classifier import SignalClassifier  # noqa: E402
from src.storage.memory_store import MemoryStore, utc_now_iso  # noqa: E402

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
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="Fetch full listing history (period='max' for daily+, adaptive warmup for shorter IPOs).",
    )
    parser.add_argument("--interval", default=DEFAULT_TIMEFRAME, help="Bar interval (e.g. 1d, 1wk, 1mo).")
    parser.add_argument("--horizon", type=int, default=14, help="Forecast horizon in bars.")
    parser.add_argument("--forward-periods", type=int, default=5, help="Signal lookahead bars.")
    parser.add_argument(
        "--schema",
        choices=[FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4],
        default=FEATURE_SCHEMA_V2,
        help="Feature schema version (v2_stationary, v3_regime, or v4_context).",
    )
    parser.add_argument(
        "--labeling",
        choices=["quantile", "triple_barrier"],
        default="triple_barrier",
        help="Signal labeling method (default: triple_barrier aligned with ATR SL/TP).",
    )
    parser.add_argument(
        "--clf-backend",
        choices=["auto", "xgboost", "hist_gb", "random_forest"],
        default="auto",
        help="Classifier backend (auto picks xgboost if installed, else hist_gb).",
    )
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply chronological temperature scaling to classifier probabilities.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Abstain to NEUTRAL/HOLD when top calibrated class probability (%) is below this threshold.",
    )
    parser.add_argument(
        "--min-edge",
        type=float,
        default=0.0,
        help="Abstain to NEUTRAL/HOLD when |bullish_mass - bearish_mass| (%) is below this threshold.",
    )
    parser.add_argument(
        "--forecaster-backend",
        choices=["auto", "dl", "quantile_gb", "sklearn"],
        default="auto",
        help="Forecaster backend (auto tries regularized BiLSTM, then quantile_gb, then RF).",
    )
    parser.add_argument(
        "--vol-normalize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize forecaster target returns by bar ATR/volatility during training.",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="Per-side slippage assumption for walk-forward backtests (default: 0.0005 = 5 bps).",
    )
    parser.add_argument(
        "--execution",
        choices=["close", "next_open"],
        default="next_open",
        help="Execution timing for walk-forward backtests (default: next_open).",
    )
    parser.add_argument(
        "--promote-only-if-better",
        action="store_true",
        help="Only overwrite existing checkpoints if new walk-forward mean Sharpe beats saved report.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Walk-forward CV fold count.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device for PyTorch models (auto, cpu, or cuda with 4GB VRAM guards).",
    )
    parser.add_argument(
        "--db",
        default=SQLITE_DB_PATH,
        help="Optional SQLite MemoryStore path for archived news alignment during v4_context training.",
    )
    parser.add_argument(
        "--fetch-news",
        action="store_true",
        help="Fetch and archive fresh news headlines before indicator engineering.",
    )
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
    if len(tickers) > 1 and args.schema not in (FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4):
        raise SystemExit(
            "Multi-asset pretraining requires --schema v2_stationary, v3_regime, or v4_context."
        )

    if args.full_history:
        effective_period = get_full_history_period(args.interval)
    elif str(args.period).strip().lower() == "auto":
        effective_period = get_recommended_period(args.interval, default_period="2y")
    else:
        effective_period = args.period

    use_full_history = bool(args.full_history or str(effective_period).strip().lower() == "max")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store: Optional[MemoryStore] = None
    if args.fetch_news or (args.schema == FEATURE_SCHEMA_V4 and Path(args.db).is_file()):
        store = MemoryStore(db_path=args.db)

    frames_by_ticker: Dict[str, pd.DataFrame] = {}
    shock_summaries: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for sym in tickers:
            if use_full_history:
                raw_df = MarketDataFetcher.fetch_full_history(
                    ticker=sym, interval=args.interval, use_disk_cache=True
                )
            else:
                raw_df = MarketDataFetcher.fetch_data(
                    ticker=sym, period=effective_period, interval=args.interval
                )
            if raw_df.empty:
                logger.warning(f"Skipping {sym}: no data returned ({effective_period}/{args.interval}).")
                continue

            news_df = None
            if args.fetch_news:
                try:
                    news_res = NewsEngine(store=store).fetch_and_score(sym, max_items=30)
                    news_df = news_res.get("news_df")
                except Exception as exc:
                    logger.warning(f"News fetch failed for {sym}: {exc}")
            elif store is not None:
                news_ctx = store.get_news_context_as_of(sym, as_of=utc_now_iso(), window_days=3650)
                news_df = news_ctx.get("news_df")

            proc_df = TechnicalIndicatorEngine.add_all_indicators(
                raw_df,
                interval=args.interval,
                ticker=sym,
                adaptive_warmup=use_full_history,
                news_df=news_df,
            )
            if proc_df.empty:
                logger.warning(
                    f"Skipping {sym}: insufficient bars after indicator warm-up (raw={len(raw_df)})."
                )
                continue
            frames_by_ticker[sym] = proc_df
            if args.schema == FEATURE_SCHEMA_V4:
                shock_summaries[sym] = summarize_historical_shocks(proc_df, top_k=5)
    finally:
        if store is not None:
            store.close()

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
        labeling_mode=args.labeling,
        backend=args.clf_backend,
        calibrate=args.calibrate,
        min_confidence_pct=args.min_confidence,
        min_edge_pct=args.min_edge,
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
        slippage=args.slippage,
        execution=args.execution,
        labeling_mode=args.labeling,
        calibrate=args.calibrate,
        min_confidence_pct=args.min_confidence,
        min_edge_pct=args.min_edge,
        clf_backend=args.clf_backend,
    )
    wf_report = wf_validator.run(
        primary_df,
        ticker=primary_ticker,
        interval=args.interval,
        raise_on_insufficient_rows=not use_full_history,
    )

    multi_ticker_wf: Optional[Dict[str, Any]] = None
    if is_multi_asset:
        per_ticker_wf: Dict[str, Dict[str, Any]] = {primary_ticker: wf_report}
        for sym, sym_df in frames_by_ticker.items():
            if sym == primary_ticker:
                continue
            per_ticker_wf[sym] = wf_validator.run(
                sym_df,
                ticker=sym,
                interval=args.interval,
                raise_on_insufficient_rows=False,
            )
        multi_ticker_wf = aggregate_multi_ticker_walk_forward(per_ticker_wf)

    # Forecaster trains on single contiguous series (primary asset) to prevent cross-asset jump windows
    forecaster = PriceTrajectoryForecaster(
        forecast_horizon=args.horizon,
        model_path=out_dir / "dl_forecaster.pth",
        feature_schema=args.schema,
        backend=args.forecaster_backend,
        normalize_targets=args.vol_normalize,
        device=args.device,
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
            device=args.device,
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

    # Optionally block overwriting better checkpoints when promoting new candidates
    report_path = out_dir / "training_metrics.json"
    should_promote = True
    if args.promote_only_if_better and report_path.exists():
        try:
            prev_summary = json.loads(report_path.read_text(encoding="utf-8"))
            prev_sharpe = float(prev_summary.get("walk_forward", {}).get("mean_sharpe_ratio", float("-inf")))
            new_sharpe = float(wf_report["summary"].get("mean_sharpe_ratio", float("-inf")))
            if new_sharpe <= prev_sharpe:
                should_promote = False
                logger.warning(
                    f"Skipping checkpoint overwrite: new mean Sharpe ({new_sharpe:.2f}) "
                    f"<= existing ({prev_sharpe:.2f})."
                )
        except Exception as exc:
            logger.warning(f"Could not compare against previous report ({exc}); promoting new checkpoints.")

    if should_promote:
        classifier.save_model()
        forecaster.save_model()
        if rl_agent is not None:
            rl_agent.save_model()

    summary: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "promoted": should_promote,
        "ticker": trained_label,
        "tickers": list(frames_by_ticker.keys()),
        "primary_ticker": primary_ticker,
        "period": effective_period,
        "interval": args.interval,
        "horizon": args.horizon,
        "feature_schema": args.schema,
        "labeling_mode": args.labeling,
        "device": args.device,
        "rows_after_indicators": total_rows,
        "classifier": cls_metrics.get("metadata", {}),
        "forecaster": fc_metrics,
        "walk_forward": wf_report["summary"],
        "walk_forward_folds": wf_report["folds"],
    }
    if multi_ticker_wf is not None:
        summary["multi_ticker_walk_forward"] = multi_ticker_wf
    if shock_summaries:
        summary["historical_shocks"] = shock_summaries
    if rl_summary:
        summary["rl_benchmark"] = rl_summary

    serialized = json.dumps(_sanitize_json(summary), indent=2, default=str, allow_nan=False)
    if should_promote:
        report_path.write_text(serialized, encoding="utf-8")
        logger.info(f"Training report written to {report_path}")
    else:
        logger.info("Candidate metrics computed (existing checkpoints preserved):")
    print(serialized)


if __name__ == "__main__":
    main()
