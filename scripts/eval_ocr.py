"""
OCR Evaluation Script against the local TradingView sample screenshots.

Usage:
    python scripts/eval_ocr.py
    python scripts/eval_ocr.py --charts-dir data/sample_charts --cpu
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import SAMPLE_CHARTS_DIR  # noqa: E402
from src.vision.ocr_engine import ChartOCREngine  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EvalOCR")

# Ground-truth expectations for the 5 reference desktop TradingView screenshots
EXPECTED_SAMPLES: Dict[str, Dict[str, Any]] = {
    "Screenshot 2026-08-06 211930.png": {"ticker": "NVDA", "timeframe": "1d", "price": 218.11},
    "Screenshot 2026-08-06 211959.png": {"ticker": "IBM", "timeframe": "1d", "price": 233.03},
    "Screenshot 2026-08-06 212200.png": {"ticker": "GC=F", "timeframe": "1d", "price": 5077.94},
    "Screenshot 2026-08-06 212235.png": {"ticker": "AAPL", "timeframe": "1d", "price": 309.94},
    "Screenshot 2026-08-06 212311.png": {"ticker": "CL=F", "timeframe": "1d", "price": 77.99},
}


def evaluate_charts(
    charts_dir: Path,
    engine: ChartOCREngine,
    expected: Dict[str, Dict[str, Any]] = EXPECTED_SAMPLES,
) -> Dict[str, Any]:
    """Runs OCR extraction over expected sample charts and scores accuracy."""
    results: List[Dict[str, Any]] = []
    exact_ticker_tf = 0
    evaluated = 0

    for filename, truth in expected.items():
        path = charts_dir / filename
        if not path.exists():
            results.append({"file": filename, "status": "missing"})
            continue

        evaluated += 1
        pred = engine.extract_metadata(path, input_is_rgb=False)
        ticker_ok = pred["ticker"] == truth["ticker"]
        tf_ok = pred["timeframe"] == truth["timeframe"]
        if ticker_ok and tf_ok:
            exact_ticker_tf += 1

        price_err_pct = None
        if pred.get("observed_price") is not None and truth.get("price"):
            price_err_pct = round(
                abs(pred["observed_price"] - truth["price"]) / truth["price"] * 100.0, 2
            )

        results.append(
            {
                "file": filename,
                "status": "fallback" if pred.get("fallback_used") else "ok",
                "expected": truth,
                "predicted": {
                    "ticker": pred["ticker"],
                    "timeframe": pred["timeframe"],
                    "price": pred.get("observed_price"),
                    "confidence": pred["confidence_score"],
                },
                "ticker_match": ticker_ok,
                "timeframe_match": tf_ok,
                "price_error_pct": price_err_pct,
                "raw_text": pred.get("raw_text", []),
            }
        )

    accuracy = round((exact_ticker_tf / evaluated * 100.0), 1) if evaluated else 0.0
    return {
        "evaluated": evaluated,
        "exact_ticker_and_timeframe": exact_ticker_tf,
        "accuracy_pct": accuracy,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ChartOCREngine on sample charts.")
    parser.add_argument("--charts-dir", type=Path, default=SAMPLE_CHARTS_DIR)
    parser.add_argument("--cpu", action="store_true", help="Force EasyOCR CPU mode.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional EasyOCR model storage directory.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable EasyOCR model downloads (use local cached weights only).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    engine = ChartOCREngine(
        gpu=not args.cpu,
        auto_init=True,
        model_storage_directory=str(args.model_dir) if args.model_dir is not None else None,
        download_enabled=not args.no_download,
    )
    report = evaluate_charts(args.charts_dir, engine)

    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
