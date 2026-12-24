"""
Ensemble Consensus Module
Checks directional agreement between the SignalClassifier (short-term action)
and PriceTrajectoryForecaster (14-period drift) to flag conflicting signals.
"""

from typing import Any, Dict


def evaluate_consensus(
    signal_res: Dict[str, Any],
    trajectory_res: Dict[str, Any],
    neutral_drift_pct: float = 0.5,
) -> Dict[str, Any]:
    """
    Compares classifier signal direction against forecast horizon drift.

    Returns
    -------
    dict with keys:
      - status: 'ALIGNED' | 'PARTIAL' | 'MIXED'
      - badge: short UI label
      - forecast_drift_pct: projected end-of-horizon % move
      - explanation: human-readable rationale
    """
    label = str(signal_res.get("signal_label", "NEUTRAL / HOLD")).upper()
    last_price = float(trajectory_res["last_observed_price"])
    end_price = float(trajectory_res["forecast_prices"][-1])
    drift_pct = ((end_price - last_price) / last_price * 100.0) if last_price > 0 else 0.0

    if "BUY" in label:
        clf_dir = 1
    elif "SELL" in label:
        clf_dir = -1
    else:
        clf_dir = 0

    if drift_pct > neutral_drift_pct:
        fc_dir = 1
    elif drift_pct < -neutral_drift_pct:
        fc_dir = -1
    else:
        fc_dir = 0

    if clf_dir != 0 and clf_dir == fc_dir:
        status = "ALIGNED"
        badge = "🟢 ALIGNED"
        direction_word = "bullish" if clf_dir == 1 else "bearish"
        explanation = (
            f"Classifier ({label}) and {len(trajectory_res['forecast_prices'])}-bar forecast "
            f"({drift_pct:+.2f}%) both indicate a {direction_word} bias."
        )
    elif clf_dir == 0 and fc_dir == 0:
        status = "ALIGNED"
        badge = "🟡 ALIGNED (NEUTRAL)"
        explanation = (
            f"Classifier is neutral and projected drift ({drift_pct:+.2f}%) stays within "
            f"±{neutral_drift_pct:.1f}%."
        )
    elif clf_dir == 0 or fc_dir == 0:
        status = "PARTIAL"
        badge = "🟡 PARTIAL"
        explanation = (
            f"One model is neutral while the other leans "
            f"({label} vs {drift_pct:+.2f}% drift)."
        )
    else:
        status = "MIXED"
        badge = "⚠️ MIXED / CAUTION"
        explanation = (
            f"Signal conflict: Classifier predicts {label}, while trajectory forecaster "
            f"projects {drift_pct:+.2f}% drift in the opposite direction."
        )

    return {
        "status": status,
        "badge": badge,
        "forecast_drift_pct": round(drift_pct, 2),
        "explanation": explanation,
    }
