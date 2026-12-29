"""
Causal Price, Gap & Volume Anomaly Detector
Computes strictly causal (<= t, zero look-ahead) shock context features for v4_context
and summarizes historical shock events across full listing histories.
"""

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

SHOCK_FEATURE_COLS: List[str] = [
    "Return_ZScore_20",
    "Volume_Shock_ZScore_20",
    "Gap_Shock",
    "Event_Shock_Score",
    "Days_Since_Shock",
]


def _extract_atr_norm(work: pd.DataFrame) -> pd.Series:
    """Extracts or causally computes ATR_norm without look-ahead."""
    if "ATR_norm" in work.columns:
        return pd.to_numeric(work["ATR_norm"], errors="coerce")
    if {"High", "Low", "Close"}.issubset(work.columns):
        high = pd.to_numeric(work["High"], errors="coerce")
        low = pd.to_numeric(work["Low"], errors="coerce")
        close = pd.to_numeric(work["Close"], errors="coerce")
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                (high - low).abs(),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(window=14, min_periods=5).mean()
        return atr / close.replace(0.0, np.nan)
    return pd.Series(np.nan, index=work.index, dtype=float)


def _extract_returns(work: pd.DataFrame) -> pd.Series:
    """Extracts or computes causal percentage returns."""
    if "Return" in work.columns:
        return pd.to_numeric(work["Return"], errors="coerce")
    price_col = "Adj Close" if "Adj Close" in work.columns else "Close"
    if price_col in work.columns:
        px = pd.to_numeric(work[price_col], errors="coerce")
        safe_px = px.where(px > 0.0)
        return safe_px.pct_change()
    return pd.Series(np.nan, index=work.index, dtype=float)


def compute_causal_shock_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly causal (<= t) price, gap, and volume shock features:
      - Return_ZScore_20: (Return_t - mean(Return_{t-20..t-1})) / std(Return_{t-20..t-1}), clipped [-10, 10]
      - Volume_Shock_ZScore_20: trailing 20-bar z-score of log1p(Volume) (0.0 on zero-volume feeds)
      - Gap_Shock: (Open_t - Close_{t-1}) / Close_{t-1} guarded by (Open_t > 0) & (Close_{t-1} > 0), clipped [-0.5, 0.5]
      - Event_Shock_Score: signed shock magnitude when |Return_ZScore_20| >= 2.5 or |Gap_Shock| >= 3 * ATR_norm_{t-1} or Volume_Shock_ZScore_20 >= 2.5
      - Days_Since_Shock: exp(-bars_since_last_shock / 10.0) in [0.0, 1.0]
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=SHOCK_FEATURE_COLS)

    was_monotonic = df.index.is_monotonic_increasing
    work = df if was_monotonic else df.sort_index()

    ret = _extract_returns(work)
    ret_mean_prev = ret.shift(1).rolling(window=20, min_periods=5).mean()
    ret_std_prev = ret.shift(1).rolling(window=20, min_periods=5).std()
    valid_ret_z = ret.notna() & ret_mean_prev.notna() & ret_std_prev.notna() & (ret_std_prev > 1e-12)
    ret_z_vals = np.where(
        valid_ret_z,
        (ret - ret_mean_prev) / ret_std_prev.where(ret_std_prev > 1e-12, 1.0),
        0.0,
    )
    ret_z = pd.Series(ret_z_vals, index=work.index, dtype=float).fillna(0.0).clip(-10.0, 10.0)

    if "Volume" in work.columns:
        vol = pd.to_numeric(work["Volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        vol = pd.Series(0.0, index=work.index, dtype=float)

    if (vol <= 0.0).all():
        vol_z = pd.Series(0.0, index=work.index, dtype=float)
    else:
        log_vol = np.log1p(vol)
        v_mean_prev = log_vol.shift(1).rolling(window=20, min_periods=5).mean()
        v_std_prev = log_vol.shift(1).rolling(window=20, min_periods=5).std()
        valid_vol_z = v_mean_prev.notna() & v_std_prev.notna() & (v_std_prev > 1e-12)
        vol_z_vals = np.where(
            valid_vol_z,
            (log_vol - v_mean_prev) / v_std_prev.where(v_std_prev > 1e-12, 1.0),
            0.0,
        )
        vol_z = pd.Series(vol_z_vals, index=work.index, dtype=float).fillna(0.0).clip(-10.0, 10.0)

    if {"Open", "Close"}.issubset(work.columns):
        open_t = pd.to_numeric(work["Open"], errors="coerce")
        prev_close = pd.to_numeric(work["Close"], errors="coerce").shift(1)
        valid_gap = open_t.notna() & prev_close.notna() & (open_t > 0.0) & (prev_close > 0.0)
        safe_prev_close = prev_close.where(prev_close > 0.0, 1.0)
        gap_vals = np.where(valid_gap, (open_t - prev_close) / safe_prev_close, 0.0)
        gap = pd.Series(gap_vals, index=work.index, dtype=float).fillna(0.0).clip(-0.5, 0.5)
    else:
        gap = pd.Series(0.0, index=work.index, dtype=float)

    atr_norm = _extract_atr_norm(work)
    atr_prev = atr_norm.shift(1)

    cond_ret = ret_z.abs() >= 2.5
    cond_gap = atr_prev.notna() & (atr_prev > 1e-8) & (gap.abs() >= 3.0 * atr_prev)
    cond_vol = vol_z >= 2.5
    triggered = cond_ret | cond_gap | cond_vol

    safe_atr = atr_prev.where(atr_prev > 1e-4, 1e-4).fillna(1e-4)
    gap_mag = np.where(cond_gap, np.minimum(10.0, gap.abs() / safe_atr), 0.0)
    vol_mag = np.where(cond_vol, np.minimum(10.0, vol_z.clip(lower=0.0)), 0.0)
    mag = np.maximum(ret_z.abs().to_numpy(), np.maximum(gap_mag, vol_mag))

    ret_arr = ret.fillna(0.0).to_numpy()
    ret_z_arr = ret_z.to_numpy()
    gap_arr = gap.to_numpy()

    sign = np.where(
        ret_z_arr != 0.0,
        np.sign(ret_z_arr),
        np.where(gap_arr != 0.0, np.sign(gap_arr), np.where(ret_arr < 0.0, -1.0, 1.0)),
    )
    shock_scores = np.where(triggered.to_numpy(), np.clip(sign * mag, -10.0, 10.0), 0.0)

    days_since = np.zeros(len(work), dtype=float)
    last_shock_idx = -1
    for i in range(len(work)):
        if shock_scores[i] != 0.0:
            last_shock_idx = i
            days_since[i] = 1.0
        elif last_shock_idx >= 0:
            days_since[i] = math.exp(-(i - last_shock_idx) / 10.0)
        else:
            days_since[i] = 0.0

    out = pd.DataFrame(
        {
            "Return_ZScore_20": ret_z.to_numpy(),
            "Volume_Shock_ZScore_20": vol_z.to_numpy(),
            "Gap_Shock": gap.to_numpy(),
            "Event_Shock_Score": shock_scores,
            "Days_Since_Shock": days_since,
        },
        index=work.index,
    )

    if not was_monotonic:
        out = out.reindex(df.index)
    return out


def summarize_historical_shocks(df: pd.DataFrame, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Returns up to ``top_k`` dated historical shock events sorted by |shock_score| descending.
    Each item contains: date, return_pct, volume_zscore, gap_pct, shock_score, driver_tag.
    """
    if df is None or df.empty or top_k <= 0:
        return []

    work = df.copy()
    if not work.index.is_monotonic_increasing:
        work = work.sort_index()

    if not set(SHOCK_FEATURE_COLS).issubset(work.columns):
        shock_df = compute_causal_shock_features(work)
        for col in SHOCK_FEATURE_COLS:
            work[col] = shock_df[col]

    ret_series = _extract_returns(work).fillna(0.0)
    atr_prev = _extract_atr_norm(work).shift(1)

    shocks = work[work["Event_Shock_Score"].abs() > 0.0].copy()
    if shocks.empty:
        return []

    shocks["_abs_score"] = shocks["Event_Shock_Score"].abs()
    shocks = shocks.sort_values(by="_abs_score", ascending=False, kind="mergesort").head(int(top_k))

    events: List[Dict[str, Any]] = []
    for idx, row in shocks.iterrows():
        if isinstance(idx, pd.Timestamp):
            date_str = idx.strftime("%Y-%m-%d")
        else:
            date_str = str(idx)

        ret_val = float(ret_series.loc[idx])
        vol_z_val = float(row["Volume_Shock_ZScore_20"])
        gap_val = float(row["Gap_Shock"])
        score_val = float(row["Event_Shock_Score"])
        atr_val = atr_prev.loc[idx]
        gap_trigger = abs(gap_val) >= 0.02 or (
            pd.notna(atr_val) and float(atr_val) > 1e-8 and abs(gap_val) >= 3.0 * float(atr_val)
        )

        if gap_trigger:
            driver_tag = "GAP_DOWN_SELLOFF" if gap_val < 0.0 else "GAP_UP_SURGE"
        elif vol_z_val >= 2.5:
            driver_tag = "HIGH_VOLUME_SURGE"
        else:
            driver_tag = "VOLATILITY_SPIKE"

        events.append(
            {
                "date": date_str,
                "return_pct": round(ret_val * 100.0, 2),
                "volume_zscore": round(vol_z_val, 2),
                "gap_pct": round(gap_val * 100.0, 2),
                "shock_score": round(score_val, 2),
                "driver_tag": driver_tag,
            }
        )
    return events
