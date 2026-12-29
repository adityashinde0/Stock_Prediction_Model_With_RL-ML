"""
Self-Learning Outcome Settlement & Gated Update CLI

Settles due predictions against realized market data, categorizes misses,
and triggers a gated incremental/RL update if enough non-contaminated
outcomes have settled (or if --force is passed).

Examples:
    python scripts/evaluate_and_update.py --db data/stockpred.db
    python scripts/evaluate_and_update.py --db data/stockpred.db --force --tickers BTC-USD,AAPL --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import FEATURE_SCHEMA_V4, MODELS_DIR, SQLITE_DB_PATH  # noqa: E402
from src.data.fetcher import MarketDataFetcher  # noqa: E402
from src.models.self_learning import PredictionEvaluator, SelfLearningPipeline  # noqa: E402
from src.storage.memory_store import MemoryStore  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EvaluateAndUpdateCLI")


def _parse_tickers(raw: str) -> Optional[List[str]]:
    if not raw or not raw.strip():
        return None
    items = [t.strip().upper() for t in raw.split(",") if t.strip()]
    seen: set[str] = set()
    out: List[str] = []
    for sym in items:
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out or None


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Settle due predictions and run gated self-learning model updates."
    )
    parser.add_argument(
        "--db",
        default=SQLITE_DB_PATH,
        help="Path to SQLite MemoryStore database (default: data/stockpred.db).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory holding model checkpoints (default: models/).",
    )
    parser.add_argument(
        "--tickers",
        default="",
        help="Optional comma-separated ticker override for self-learning retraining.",
    )
    parser.add_argument(
        "--min-settled",
        type=int,
        default=5,
        help="Minimum non-contaminated settled outcomes required before gated update.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force candidate training & gate evaluation even if settled count < --min-settled.",
    )
    parser.add_argument(
        "--train-rl",
        action="store_true",
        help="Include DQNTradingAgent in the gated self-learning update.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="cpu",
        help="Compute device for PyTorch forecaster / RL models (default: cpu).",
    )
    parser.add_argument(
        "--schema",
        default=FEATURE_SCHEMA_V4,
        help="Target feature schema for self-learning updates (default: v4_context).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write structured settlement + update report JSON.",
    )
    args = parser.parse_args(argv)

    tickers = _parse_tickers(args.tickers)
    with MemoryStore(db_path=args.db) as store:
        evaluator = PredictionEvaluator(store=store, fetcher=MarketDataFetcher)
        settlement_summary = evaluator.settle_due_predictions()

        pipeline = SelfLearningPipeline(
            store=store, models_dir=args.models_dir, fetcher=MarketDataFetcher
        )
        update_summary = pipeline.run_gated_update(
            tickers=tickers,
            min_settled=args.min_settled,
            force=args.force,
            train_rl=args.train_rl,
            device=args.device,
            schema=args.schema,
            trigger_reason="cli_force" if args.force else "cli_evaluate_and_update",
        )

    report = {
        "settlement": settlement_summary,
        "update": update_summary,
    }
    serialized = json.dumps(report, indent=2, default=str)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized, encoding="utf-8")
        logger.info(f"Wrote evaluate_and_update report to {args.json_out}")
    print(serialized)
    return report


if __name__ == "__main__":
    main()
