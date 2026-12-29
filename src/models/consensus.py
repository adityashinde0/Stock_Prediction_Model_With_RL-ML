"""
Ensemble Consensus Module
Checks directional agreement between the SignalClassifier (short-term action)
and PriceTrajectoryForecaster (14-period drift) to flag conflicting signals.
"""

import copy
from typing import Any, Dict, Optional

from src.config import SIGNAL_LABELS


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
        badge = "ALIGNED"
        direction_word = "bullish" if clf_dir == 1 else "bearish"
        explanation = (
            f"Classifier ({label}) and {len(trajectory_res['forecast_prices'])}-bar forecast "
            f"({drift_pct:+.2f}%) both indicate a {direction_word} bias."
        )
    elif clf_dir == 0 and fc_dir == 0:
        status = "ALIGNED"
        badge = "ALIGNED (NEUTRAL)"
        explanation = (
            f"Classifier is neutral and projected drift ({drift_pct:+.2f}%) stays within "
            f"±{neutral_drift_pct:.1f}%."
        )
    elif clf_dir == 0 or fc_dir == 0:
        status = "PARTIAL"
        badge = "PARTIAL"
        explanation = (
            f"One model is neutral while the other leans "
            f"({label} vs {drift_pct:+.2f}% drift)."
        )
    else:
        status = "MIXED"
        badge = "MIXED / CAUTION"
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


def apply_news_sentiment_adjustment(
    signal_res: Dict[str, Any],
    trajectory_res: Dict[str, Any],
    news_context: Optional[Dict[str, Any]],
    max_prob_shift: float = 0.08,
    max_drift_shift_pct: float = 1.0,
) -> Dict[str, Any]:
    """
    Applies a bounded, auditable post-model news sentiment adjustment when
    ``coverage_count >= 1`` and ``|sentiment_score| >= 0.15``.

    - Shifts bullish vs. bearish class probabilities bounded by ``max_prob_shift``
      (default ``0.08`` = 8.0 percentage points), renormalizes to ``100.0%``,
      and recomputes ``signal_class`` / ``signal_label`` / ``confidence_score``
      while preserving neutral/abstention safety.
    - Shifts trajectory forecast end drift bounded by ``max_drift_shift_pct``
      (default ``±1.0%``) across ``forecast_prices``, ``upper_bounds``, and
      ``lower_bounds``.

    Returns updated copies plus ``news_adjustment_applied`` metadata.
    """
    adj_signal = copy.deepcopy(signal_res) if signal_res else {}
    adj_traj = copy.deepcopy(trajectory_res) if trajectory_res else {}

    ctx = news_context or {}
    coverage_count = int(ctx.get("coverage_count", 0) or 0)
    raw_sent = float(ctx.get("sentiment_score", 0.0) or 0.0)
    sentiment_score = max(-1.0, min(1.0, raw_sent))

    if coverage_count < 1 or abs(sentiment_score) < 0.15:
        meta = {
            "applied": False,
            "reason": "insufficient_coverage_or_neutral_sentiment",
            "sentiment_score": round(sentiment_score, 4),
            "coverage_count": coverage_count,
            "prob_shift_pct": 0.0,
            "drift_shift_pct": 0.0,
        }
        adj_signal["news_adjustment_applied"] = dict(meta)
        adj_traj["news_adjustment_applied"] = dict(meta)
        return {
            "signal_res": adj_signal,
            "trajectory_res": adj_traj,
            "news_adjustment_applied": meta,
        }

    direction = 1.0 if sentiment_score > 0.0 else -1.0
    intensity = min(1.0, abs(sentiment_score))
    max_shift_pts = (
        abs(float(max_prob_shift)) * 100.0
        if abs(float(max_prob_shift)) <= 1.0
        else abs(float(max_prob_shift))
    )
    requested_shift_pts = max_shift_pts * intensity
    drift_shift_pct = direction * abs(float(max_drift_shift_pct)) * intensity

    # 1. Adjust classifier class probabilities safely
    label_to_class = {lbl: idx for idx, lbl in SIGNAL_LABELS.items()}
    probs = dict(adj_signal.get("class_probabilities") or {})
    actual_prob_shift_pts = 0.0

    if probs:
        for lbl in SIGNAL_LABELS.values():
            probs.setdefault(lbl, 0.0)
        probs = {k: max(0.0, float(v)) for k, v in probs.items()}
        total_p = sum(probs.values())
        if total_p > 0.0:
            probs = {k: (v / total_p) * 100.0 for k, v in probs.items()}
        else:
            probs["NEUTRAL / HOLD"] = 100.0

        orig_argmax_label = max(probs, key=lambda k: probs[k])
        orig_argmax_class = label_to_class.get(orig_argmax_label, 2)
        orig_signal_class = int(adj_signal.get("signal_class", orig_argmax_class))
        was_abstained = (orig_signal_class == 2) and (orig_argmax_class != 2)

        bull_keys = ("BUY", "STRONG BUY")
        bear_keys = ("SELL", "STRONG SELL")
        source_keys = bear_keys if direction > 0.0 else bull_keys
        target_keys = bull_keys if direction > 0.0 else bear_keys

        avail_source = sum(probs[k] for k in source_keys)
        take_from_source = min(requested_shift_pts, avail_source)
        if avail_source > 0.0 and take_from_source > 0.0:
            for k in source_keys:
                probs[k] = max(0.0, probs[k] - take_from_source * (probs[k] / avail_source))

        remaining = max(0.0, requested_shift_pts - take_from_source)
        neutral_val = probs.get("NEUTRAL / HOLD", 0.0)
        take_from_neutral = 0.0
        if remaining > 0.0 and neutral_val > 55.0:
            take_from_neutral = min(remaining, neutral_val - 55.0)
            probs["NEUTRAL / HOLD"] = neutral_val - take_from_neutral

        total_shifted = take_from_source + take_from_neutral
        actual_prob_shift_pts = direction * total_shifted

        if total_shifted > 0.0:
            target_existing = sum(probs[k] for k in target_keys)
            if target_existing > 0.0:
                for k in target_keys:
                    probs[k] += total_shifted * (probs[k] / target_existing)
            else:
                probs[target_keys[0]] += 0.65 * total_shifted
                probs[target_keys[1]] += 0.35 * total_shifted

        # Renormalize cleanly to 100.00%
        norm_sum = sum(probs.values())
        if norm_sum > 0.0:
            probs = {k: round((v / norm_sum) * 100.0, 2) for k, v in probs.items()}
            diff = round(100.0 - sum(probs.values()), 2)
            if abs(diff) > 0.0:
                top_k = max(probs, key=lambda k: probs[k])
                probs[top_k] = round(max(0.0, probs[top_k] + diff), 2)

        new_top_label = max(probs, key=lambda k: probs[k])
        new_top_class = label_to_class.get(new_top_label, 2)
        if was_abstained:
            new_signal_class = 2
            new_signal_label = SIGNAL_LABELS[2]
        else:
            new_signal_class = new_top_class
            new_signal_label = SIGNAL_LABELS.get(new_signal_class, new_top_label)

        adj_signal["class_probabilities"] = probs
        adj_signal["signal_class"] = new_signal_class
        adj_signal["signal_label"] = new_signal_label
        adj_signal["confidence_score"] = round(float(max(probs.values())), 2)

    # 2. Adjust trajectory forecast end drift bounded by max_drift_shift_pct
    fc_prices = list(adj_traj.get("forecast_prices") or [])
    if fc_prices:
        last_obs = float(adj_traj.get("last_observed_price", fc_prices[0]) or fc_prices[0])
        decimals = 4 if abs(last_obs) < 10.0 else 2
        n_steps = len(fc_prices)
        upper = list(adj_traj.get("upper_bounds") or fc_prices)
        lower = list(adj_traj.get("lower_bounds") or fc_prices)

        new_fc, new_up, new_lo = [], [], []
        for idx in range(n_steps):
            step_frac = (idx + 1) / float(n_steps)
            mult = 1.0 + (drift_shift_pct / 100.0) * step_frac
            p_val = round(float(fc_prices[idx]) * mult, decimals)
            u_val = round(float(upper[idx]) * mult, decimals)
            l_val = round(float(lower[idx]) * mult, decimals)
            new_fc.append(p_val)
            new_up.append(max(p_val, u_val))
            new_lo.append(min(p_val, l_val))

        adj_traj["forecast_prices"] = new_fc
        if "upper_bounds" in adj_traj:
            adj_traj["upper_bounds"] = new_up
        if "lower_bounds" in adj_traj:
            adj_traj["lower_bounds"] = new_lo

    meta = {
        "applied": True,
        "reason": "news_sentiment_threshold_met",
        "sentiment_score": round(sentiment_score, 4),
        "coverage_count": coverage_count,
        "prob_shift_pct": round(actual_prob_shift_pts, 4),
        "drift_shift_pct": round(drift_shift_pct, 4),
    }
    adj_signal["news_adjustment_applied"] = dict(meta)
    adj_traj["news_adjustment_applied"] = dict(meta)
    return {
        "signal_res": adj_signal,
        "trajectory_res": adj_traj,
        "news_adjustment_applied": meta,
    }
