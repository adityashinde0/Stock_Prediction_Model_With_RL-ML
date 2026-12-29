"""
Automated Outcome Evaluation & Gated Self-Learning Pipeline
Settles dual-horizon predictions (signal_5bar, trajectory_14bar) idempotently,
categorizes misses, applies anti-contamination error-sample upweighting strictly
inside chronological training slices, compares loaded baseline vs. staged
candidate checkpoints on untouched holdout data, and atomically promotes or
rolls back with SHA-256 verification and .bak recovery.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.backtester.walk_forward import WalkForwardValidator
from src.config import (
    DEFAULT_TICKER,
    FEATURE_SCHEMA_V4,
    INTRADAY_MAX_PERIOD,
    MODELS_DIR,
    get_exchange_close_cutoff_utc,
)
from src.data.fetcher import MarketDataFetcher
from src.data.indicators import TechnicalIndicatorEngine
from src.models._integrity import verify_sha256_sidecar
from src.models.forecaster import PriceTrajectoryForecaster
from src.models.rl_agent import DQNTradingAgent
from src.models.signal_classifier import SignalClassifier
from src.storage.memory_store import MemoryStore, normalize_utc_iso, utc_now_iso

logger = logging.getLogger("SelfLearning")


def _fetch_history_compat(fetcher: Any, ticker: str, interval: str = "1d") -> pd.DataFrame:
    """Fetches full history via MarketDataFetcher or compatible mock."""
    if hasattr(fetcher, "fetch_full_history"):
        try:
            df = fetcher.fetch_full_history(ticker=ticker, interval=interval, use_disk_cache=True)
            if df is not None and not df.empty:
                return df
        except TypeError:
            df = fetcher.fetch_full_history(ticker, interval)
            if df is not None and not df.empty:
                return df
        except Exception as exc:
            logger.warning(f"fetch_full_history failed for {ticker}: {exc}")

    if hasattr(fetcher, "fetch_data"):
        try:
            return fetcher.fetch_data(ticker=ticker, period="max", interval=interval)
        except Exception as exc:
            logger.warning(f"fetch_data fallback failed for {ticker}: {exc}")
    return pd.DataFrame()


def _bar_close_utc_iso(ts: pd.Timestamp, ticker: str, interval: str) -> str:
    """Maps a DataFrame bar timestamp to its exchange-aware UTC ISO8601 close timestamp."""
    clean_interval = str(interval).strip().lower()
    t = pd.Timestamp(ts)
    if clean_interval in INTRADAY_MAX_PERIOD:
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    cutoff_hms = get_exchange_close_cutoff_utc(ticker)
    naive = t.tz_localize(None) if t.tzinfo is not None else t
    return f"{naive.strftime('%Y-%m-%d')}T{cutoff_hms}Z"


class PredictionEvaluator:
    """
    Dual-horizon outcome evaluator for persisted ticker and chart-image predictions.
    """

    EXPIRATION_GRACE_DAYS = 30

    def __init__(self, store: MemoryStore, fetcher: Any = MarketDataFetcher) -> None:
        self.store = store
        self.fetcher = fetcher

    @staticmethod
    def _validate_prediction_record(pred: Dict[str, Any]) -> Optional[str]:
        """Validates stored prediction fields and JSON integrity; returns error note or None."""
        try:
            obs = float(pred["observed_price"])
            pred_px = float(pred["predicted_price"])
            if not (math.isfinite(obs) and obs > 0.0 and math.isfinite(pred_px) and pred_px > 0.0):
                return "non_positive_or_non_finite_prices"
            normalize_utc_iso(pred["anchor_date"])
            normalize_utc_iso(pred["signal_target_date"])
            normalize_utc_iso(pred["target_date"])

            traj_raw = pred.get("predicted_trajectory_json")
            if traj_raw is not None and str(traj_raw).strip() != "":
                parsed = json.loads(str(traj_raw))
                if not isinstance(parsed, list):
                    return "corrupt_predicted_trajectory_type"
                for val in parsed:
                    fval = float(val)
                    if not (math.isfinite(fval) and fval > 0.0):
                        return "corrupt_predicted_trajectory_values"
        except Exception as exc:
            return f"corrupt_prediction_payload: {exc}"
        return None

    @staticmethod
    def _resolve_bar_for_target(
        market_df: pd.DataFrame,
        target_iso: str,
        as_of_dt: datetime,
        ticker: str,
        interval: str,
    ) -> Optional[Tuple[pd.Timestamp, float, str]]:
        """
        Resolves the closing price on or immediately after ``target_iso`` (handling
        weekends/holidays) while strictly respecting ``<= as_of_dt``.
        """
        if market_df is None or market_df.empty:
            return None

        work = market_df.sort_index() if not market_df.index.is_monotonic_increasing else market_df
        if not isinstance(work.index, pd.DatetimeIndex):
            return None

        target_dt = datetime.fromisoformat(target_iso.replace("Z", "+00:00"))
        clean_interval = str(interval).strip().lower()
        is_intraday = clean_interval in INTRADAY_MAX_PERIOD
        price_col = "Adj Close" if "Adj Close" in work.columns else "Close"

        for idx_ts, row in work.iterrows():
            px = float(row[price_col])
            if not (math.isfinite(px) and px > 0.0):
                continue

            bar_close_iso = _bar_close_utc_iso(pd.Timestamp(idx_ts), ticker=ticker, interval=interval)
            bar_close_dt = datetime.fromisoformat(bar_close_iso.replace("Z", "+00:00"))

            if is_intraday:
                matches_target = bar_close_dt >= target_dt
            else:
                matches_target = pd.Timestamp(idx_ts).date() >= target_dt.date()

            if matches_target:
                if bar_close_dt <= as_of_dt or (not is_intraday and pd.Timestamp(idx_ts).date() <= as_of_dt.date()):
                    return pd.Timestamp(idx_ts), px, bar_close_iso
                return None
        return None

    @staticmethod
    def _categorize_outcome(
        directional_hit: int,
        pct_price_error: float,
        actual_return_pct: float,
        predicted_return_pct: float,
        market_df: pd.DataFrame,
        anchor_iso: str,
        actual_bar_ts: pd.Timestamp,
        anomaly_context: Dict[str, Any],
    ) -> Tuple[str, float]:
        """Classifies outcome into HIT, MAGNITUDE_MISS, SHOCK_REVERSAL, REGIME_SHIFT, or DIRECTION_MISS."""
        anchor_date = datetime.fromisoformat(anchor_iso.replace("Z", "+00:00")).date()
        price_col = "Adj Close" if "Adj Close" in market_df.columns else "Close"
        max_abs_daily_move_pct = 0.0

        try:
            work = market_df.sort_index() if not market_df.index.is_monotonic_increasing else market_df
            rets = pd.to_numeric(work[price_col], errors="coerce").pct_change().abs() * 100.0
            if isinstance(work.index, pd.DatetimeIndex):
                mask = (work.index.date > anchor_date) & (work.index.date <= actual_bar_ts.date())
                if mask.any():
                    window_rets = rets.loc[mask].dropna()
                    if not window_rets.empty:
                        max_abs_daily_move_pct = float(window_rets.max())
        except Exception:
            max_abs_daily_move_pct = 0.0

        if directional_hit == 1:
            if pct_price_error > 5.0:
                return "MAGNITUDE_MISS", round(max_abs_daily_move_pct, 2)
            return "HIT", round(max_abs_daily_move_pct, 2)

        prior_shock = abs(float((anomaly_context or {}).get("Event_Shock_Score", 0.0) or 0.0))
        if max_abs_daily_move_pct >= 5.0 or prior_shock >= 2.5 or abs(actual_return_pct - predicted_return_pct) >= 8.0:
            return "SHOCK_REVERSAL", round(max_abs_daily_move_pct, 2)
        if abs(actual_return_pct) >= 3.0:
            return "REGIME_SHIFT", round(max_abs_daily_move_pct, 2)
        return "DIRECTION_MISS", round(max_abs_daily_move_pct, 2)

    def settle_due_predictions(self, as_of: Optional[Any] = None) -> Dict[str, Any]:
        """
        Evaluates all due predictions as of ``as_of`` (default: current UTC).
        Idempotently records ``signal_5bar`` and ``trajectory_14bar`` outcomes and
        transitions statuses cleanly across PARTIALLY_SETTLED, SETTLED, EXPIRED, and ERROR.
        """
        as_of_iso = normalize_utc_iso(as_of, allow_now_if_none=True)
        as_of_dt = datetime.fromisoformat(as_of_iso.replace("Z", "+00:00"))
        due_preds = self.store.get_due_predictions(as_of=as_of_iso)

        market_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
        stats = {
            "as_of": as_of_iso,
            "due_count": len(due_preds),
            "settled_outcomes": 0,
            "partially_settled": 0,
            "fully_settled": 0,
            "expired": 0,
            "errors": 0,
            "skipped_pending": 0,
        }

        for pred in due_preds:
            pred_id = int(pred["id"])
            err_note = self._validate_prediction_record(pred)
            if err_note is not None:
                self.store.mark_prediction_status(pred_id, "ERROR", note=err_note)
                stats["errors"] += 1
                continue

            ticker = str(pred["ticker"]).upper()
            interval = str(pred.get("interval") or "1d").lower()
            cache_key = (ticker, interval)
            if cache_key not in market_cache:
                market_cache[cache_key] = _fetch_history_compat(self.fetcher, ticker=ticker, interval=interval)
            market_df = market_cache[cache_key]

            target_dt = datetime.fromisoformat(pred["target_date"].replace("Z", "+00:00"))
            sig_target_dt = datetime.fromisoformat(pred["signal_target_date"].replace("Z", "+00:00"))

            if market_df is None or market_df.empty:
                if as_of_dt > target_dt + timedelta(days=self.EXPIRATION_GRACE_DAYS):
                    self.store.mark_prediction_status(
                        pred_id, "EXPIRED", note="market_data_unavailable_past_30d_grace"
                    )
                    stats["expired"] += 1
                else:
                    stats["skipped_pending"] += 1
                continue

            observed_price = float(pred["observed_price"])
            predicted_price = float(pred["predicted_price"])
            traj_list = list(pred.get("predicted_trajectory") or [])
            sig_bars = max(1, int(pred.get("signal_horizon_bars", 5)))
            signal_class = int(pred["signal_class"])
            anomaly_ctx = pred.get("anomaly_context") or {}

            due_horizons = sorted(
                pred.get("due_horizons") or [],
                key=lambda h: 0 if h == "signal_5bar" else 1,
            )
            already_settled = set((pred.get("outcomes") or {}).keys())
            settled_any_for_pred = False
            expired_this_pred = False

            for horizon_kind in due_horizons:
                h_target_iso = (
                    pred["signal_target_date"]
                    if horizon_kind == "signal_5bar"
                    else pred["target_date"]
                )
                h_target_dt = sig_target_dt if horizon_kind == "signal_5bar" else target_dt
                resolved = self._resolve_bar_for_target(
                    market_df=market_df,
                    target_iso=h_target_iso,
                    as_of_dt=as_of_dt,
                    ticker=ticker,
                    interval=interval,
                )
                if resolved is None:
                    if as_of_dt > target_dt + timedelta(days=self.EXPIRATION_GRACE_DAYS):
                        self.store.mark_prediction_status(
                            pred_id, "EXPIRED", note=f"{horizon_kind}_unresolvable_past_30d_grace"
                        )
                        stats["expired"] += 1
                        expired_this_pred = True
                        break
                    continue

                actual_bar_ts, actual_price, actual_date_iso = resolved
                actual_return_pct = ((actual_price - observed_price) / observed_price) * 100.0

                if horizon_kind == "signal_5bar":
                    if len(traj_list) >= sig_bars:
                        target_pred_price = float(traj_list[sig_bars - 1])
                    else:
                        target_pred_price = predicted_price
                else:
                    target_pred_price = float(traj_list[-1]) if traj_list else predicted_price

                pred_ret_pct = ((target_pred_price - observed_price) / observed_price) * 100.0
                abs_price_error = abs(actual_price - target_pred_price)
                pct_price_error = (abs_price_error / actual_price) * 100.0 if actual_price > 0 else 0.0

                if horizon_kind == "signal_5bar":
                    if signal_class in (3, 4):
                        directional_hit = 1 if actual_return_pct > 0.0 else 0
                    elif signal_class in (0, 1):
                        directional_hit = 1 if actual_return_pct < 0.0 else 0
                    else:
                        directional_hit = 1 if abs(actual_return_pct) <= 2.0 else 0
                else:
                    if pred_ret_pct > 0.25:
                        directional_hit = 1 if actual_return_pct > 0.0 else 0
                    elif pred_ret_pct < -0.25:
                        directional_hit = 1 if actual_return_pct < 0.0 else 0
                    else:
                        directional_hit = 1 if abs(actual_return_pct) <= 2.0 else 0

                error_category, max_move_pct = self._categorize_outcome(
                    directional_hit=directional_hit,
                    pct_price_error=pct_price_error,
                    actual_return_pct=actual_return_pct,
                    predicted_return_pct=pred_ret_pct,
                    market_df=market_df,
                    anchor_iso=pred["anchor_date"],
                    actual_bar_ts=actual_bar_ts,
                    anomaly_context=anomaly_ctx,
                )

                miss_analysis = {
                    "horizon_kind": horizon_kind,
                    "observed_price": round(observed_price, 6),
                    "predicted_target_price": round(target_pred_price, 6),
                    "actual_price": round(actual_price, 6),
                    "predicted_return_pct": round(pred_ret_pct, 4),
                    "actual_return_pct": round(actual_return_pct, 4),
                    "pct_price_error": round(pct_price_error, 4),
                    "directional_hit": directional_hit,
                    "error_category": error_category,
                    "max_abs_daily_move_pct": max_move_pct,
                    "anchor_date": pred["anchor_date"],
                    "target_date": h_target_iso,
                    "actual_date": actual_date_iso,
                    "summary": (
                        f"{horizon_kind}: {error_category} "
                        f"(pred {pred_ret_pct:+.2f}% vs actual {actual_return_pct:+.2f}%)"
                    ),
                }

                future_settled = already_settled | {horizon_kind}
                new_status = "SETTLED" if "trajectory_14bar" in future_settled else "PARTIALLY_SETTLED"
                inserted = self.store.record_outcome(
                    prediction_id=pred_id,
                    horizon_kind=horizon_kind,
                    outcome_dict={
                        "settled_at": as_of_iso,
                        "actual_date": actual_date_iso,
                        "actual_price": round(actual_price, 6),
                        "actual_return_pct": round(actual_return_pct, 4),
                        "abs_price_error": round(abs_price_error, 6),
                        "pct_price_error": round(pct_price_error, 4),
                        "directional_hit": directional_hit,
                        "error_category": error_category,
                        "miss_analysis": miss_analysis,
                    },
                    new_status=new_status,
                )
                if inserted:
                    already_settled.add(horizon_kind)
                    stats["settled_outcomes"] += 1
                    settled_any_for_pred = True

            if expired_this_pred:
                continue
            if settled_any_for_pred:
                if "trajectory_14bar" in already_settled:
                    stats["fully_settled"] += 1
                else:
                    stats["partially_settled"] += 1
            elif as_of_dt > h_target_dt + timedelta(days=self.EXPIRATION_GRACE_DAYS) and not already_settled:
                stats["skipped_pending"] += 1
            else:
                stats["skipped_pending"] += 1

        return stats


class SelfLearningPipeline:
    """
    Gated incremental & RL self-learning pipeline with strict chronological holdout
    isolation, anti-contamination error-sample upweighting, loaded-baseline vs.
    staged-candidate evaluation, and atomic .bak rollback protection.
    """

    MAX_ERROR_UPWEIGHT = 1.25

    def __init__(
        self,
        store: MemoryStore,
        models_dir: Union[str, Path] = MODELS_DIR,
        fetcher: Any = MarketDataFetcher,
    ) -> None:
        self.store = store
        self.models_dir = Path(models_dir)
        self.fetcher = fetcher

    @classmethod
    def _build_train_error_weights(
        cls,
        train_df: pd.DataFrame,
        ticker: str,
        settled_outcomes: List[Dict[str, Any]],
        max_weight: float = 1.25,
    ) -> Tuple[np.ndarray, int]:
        """
        Builds bounded error-sample weights strictly inside ``train_df`` (0..holdout_start).
        Excludes ``contaminated == 1`` outcomes and matches strictly by ``(ticker, anchor_date)``.
        """
        weights = np.ones(len(train_df), dtype=np.float64)
        if train_df.empty or not settled_outcomes:
            return weights, 0

        miss_dates: set[str] = set()
        norm_ticker = str(ticker).strip().upper()
        for out in settled_outcomes:
            if int(out.get("contaminated", 0)) != 0:
                continue
            if str(out.get("ticker", "")).strip().upper() != norm_ticker:
                continue
            is_miss = int(out.get("directional_hit", 1)) == 0 or str(
                out.get("error_category", "HIT")
            ) != "HIT"
            if not is_miss:
                continue
            anchor_iso = str(out.get("anchor_date") or "").strip()
            if len(anchor_iso) >= 10:
                miss_dates.add(anchor_iso[:10])

        if not miss_dates or not isinstance(train_df.index, pd.DatetimeIndex):
            return weights, 0

        matched = 0
        clipped_w = min(float(max_weight), cls.MAX_ERROR_UPWEIGHT)
        for pos, ts in enumerate(train_df.index):
            bar_date = pd.Timestamp(ts).strftime("%Y-%m-%d")
            if bar_date in miss_dates:
                weights[pos] = clipped_w
                matched += 1
        return weights, matched

    @staticmethod
    def _collect_artifact_paths(directory: Path) -> List[Path]:
        candidates = [
            "signal_classifier.pkl",
            "signal_classifier.pkl.sha256",
            "dl_forecaster.pth",
            "dl_forecaster.pth.sha256",
            "dl_forecaster.pkl",
            "dl_forecaster.pkl.sha256",
            "price_forecaster.pkl",
            "price_forecaster.pkl.sha256",
            "rl_dqn_agent.pth",
            "rl_dqn_agent.pth.sha256",
            "training_metrics.json",
        ]
        return [directory / name for name in candidates if (directory / name).is_file()]

    @staticmethod
    def _verify_staged_artifacts(staging_dir: Path, train_rl: bool) -> None:
        clf_path = staging_dir / "signal_classifier.pkl"
        if not clf_path.is_file() or not verify_sha256_sidecar(clf_path):
            raise RuntimeError("Staged SignalClassifier artifact or SHA-256 verification failed.")
        clf_chk = SignalClassifier(model_path=clf_path)
        if not clf_chk.load_model():
            raise RuntimeError("Staged SignalClassifier failed load_model() check.")

        fc_pth = staging_dir / "dl_forecaster.pth"
        fc_pkl = staging_dir / "dl_forecaster.pkl"
        fc_price_pkl = staging_dir / "price_forecaster.pkl"
        fc_target = next((p for p in (fc_pth, fc_pkl, fc_price_pkl) if p.is_file()), fc_pth)
        if not fc_target.is_file() or not verify_sha256_sidecar(fc_target):
            raise RuntimeError("Staged forecaster artifact or SHA-256 verification failed.")
        fc_chk = PriceTrajectoryForecaster(model_path=fc_pth, device="cpu")
        if not fc_chk.load_model():
            raise RuntimeError("Staged PriceTrajectoryForecaster failed load_model() check.")

        if train_rl:
            rl_path = staging_dir / "rl_dqn_agent.pth"
            if not rl_path.is_file() or not verify_sha256_sidecar(rl_path):
                raise RuntimeError("Staged RL agent artifact or SHA-256 verification failed.")
            rl_chk = DQNTradingAgent(model_path=rl_path, device="cpu")
            if not rl_chk.load_model():
                raise RuntimeError("Staged DQNTradingAgent failed load_model() check.")

    def _atomic_promote_with_rollback(
        self, staging_dir: Path, backup_dir: Path, train_rl: bool
    ) -> None:
        """
        Verifies staged files + .sha256 sidecars, backs up existing checkpoints to
        ``.backup/<run_id>/``, atomically swaps via ``os.replace``, and restores
        ``.backup`` automatically on any failure.
        """
        self._verify_staged_artifacts(staging_dir, train_rl=train_rl)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        backup_dir.mkdir(parents=True, exist_ok=True)

        existing = self._collect_artifact_paths(self.models_dir)
        backed_up: List[Tuple[Path, Path]] = []
        for src_file in existing:
            bak_file = backup_dir / src_file.name
            shutil.copy2(src_file, bak_file)
            backed_up.append((bak_file, src_file))

        staged_files = self._collect_artifact_paths(staging_dir)
        if not staged_files:
            raise RuntimeError("No staged artifacts found to promote.")

        staged_names = {p.name for p in staged_files}
        forecaster_artifact_names = {
            "dl_forecaster.pth",
            "dl_forecaster.pth.sha256",
            "dl_forecaster.pkl",
            "dl_forecaster.pkl.sha256",
            "price_forecaster.pkl",
            "price_forecaster.pkl.sha256",
        }

        try:
            for staged_file in staged_files:
                dest_file = self.models_dir / staged_file.name
                os.replace(staged_file, dest_file)
            for old_name in forecaster_artifact_names - staged_names:
                stale_path = self.models_dir / old_name
                if stale_path.is_file():
                    stale_path.unlink()
        except Exception as exc:
            logger.error(f"Atomic promotion failed ({exc}); rolling back from {backup_dir}...")
            for bak_file, orig_file in backed_up:
                if bak_file.is_file():
                    shutil.copy2(bak_file, orig_file)
            raise

    def run_gated_update(
        self,
        tickers: Optional[List[str]] = None,
        min_settled: int = 5,
        force: bool = False,
        train_rl: bool = False,
        device: str = "cpu",
        schema: str = FEATURE_SCHEMA_V4,
        trigger_reason: str = "manual",
        rl_episodes: int = 8,
        wf_folds: int = 3,
    ) -> Dict[str, Any]:
        """
        Runs the gated self-learning update loop:
          1. Verifies >= min_settled non-contaminated outcomes (unless force=True).
          2. Builds full-history v4_context frames with causal news context.
          3. Splits each ticker into 80% train / 20% untouched chronological holdout.
          4. Upweights non-contaminated misses strictly inside train slice.
          5. Compares loaded baseline checkpoints vs. staged candidate artifacts on holdout + WF.
          6. Promotes atomically only if all independent non-regression gates pass.
        """
        settled_outcomes = self.store.get_settled_outcomes(non_contaminated_only=True, limit=500)
        settled_count = len(settled_outcomes)

        if settled_count < int(min_settled) and not force:
            return {
                "status": "skipped_insufficient_settled",
                "promoted": False,
                "settled_count": settled_count,
                "min_settled": int(min_settled),
            }

        target_tickers: List[str] = []
        if tickers:
            for t in tickers:
                sym = str(t).strip().upper()
                if sym and sym not in target_tickers:
                    target_tickers.append(sym)
        else:
            for out in settled_outcomes:
                sym = str(out.get("ticker") or "").strip().upper()
                if sym and sym not in target_tickers:
                    target_tickers.append(sym)
        if not target_tickers:
            target_tickers = [DEFAULT_TICKER]

        train_frames: Dict[str, pd.DataFrame] = {}
        holdout_frames: Dict[str, pd.DataFrame] = {}
        full_frames: Dict[str, pd.DataFrame] = {}
        extra_weights_by_ticker: Dict[str, np.ndarray] = {}
        matched_error_rows = 0

        for sym in target_tickers:
            raw_df = _fetch_history_compat(self.fetcher, ticker=sym, interval="1d")
            if raw_df is None or raw_df.empty:
                continue
            news_ctx = self.store.get_news_context_as_of(sym, as_of=utc_now_iso(), window_days=3650)
            proc_df = TechnicalIndicatorEngine.add_all_indicators(
                raw_df,
                interval="1d",
                ticker=sym,
                adaptive_warmup=True,
                news_df=news_ctx.get("news_df"),
            )
            if proc_df.empty or len(proc_df) < 40:
                continue

            holdout_start = int(len(proc_df) * 0.8)
            if holdout_start < 25 or (len(proc_df) - holdout_start) < 10:
                continue

            tr_df = proc_df.iloc[:holdout_start].copy()
            ho_df = proc_df.iloc[holdout_start:].copy()
            err_w, matched = self._build_train_error_weights(
                tr_df, ticker=sym, settled_outcomes=settled_outcomes, max_weight=self.MAX_ERROR_UPWEIGHT
            )
            matched_error_rows += matched
            train_frames[sym] = tr_df
            holdout_frames[sym] = ho_df
            full_frames[sym] = proc_df
            extra_weights_by_ticker[sym] = err_w

        if not train_frames:
            return {
                "status": "skipped_insufficient_market_data",
                "promoted": False,
                "settled_count": settled_count,
                "tickers": target_tickers,
            }

        primary_ticker = next(iter(train_frames))
        primary_full = full_frames[primary_ticker]
        primary_train = train_frames[primary_ticker]
        primary_holdout = holdout_frames[primary_ticker]
        primary_weights = extra_weights_by_ticker[primary_ticker]

        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        staging_dir = self.models_dir / ".staging" / run_id
        backup_dir = self.models_dir / ".backup" / run_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Evaluate actual loaded baseline checkpoints on untouched holdout ──
        base_clf = SignalClassifier(
            model_path=self.models_dir / "signal_classifier.pkl",
            feature_schema=schema,
        )
        has_base_clf = base_clf.load_model()
        base_clf_eval: Optional[Dict[str, Any]] = None
        base_wf_sharpe: Optional[float] = None
        if has_base_clf:
            try:
                base_clf_eval = base_clf.evaluate_on_df(
                    primary_holdout, forward_periods=5, interval="1d", ticker=primary_ticker
                )
                base_wf = WalkForwardValidator(
                    n_splits=wf_folds,
                    feature_schema=base_clf.feature_schema,
                    forward_periods=5,
                    slippage=0.0005,
                    execution="next_open",
                    labeling_mode=base_clf.labeling_mode,
                    calibrate=bool(base_clf.metadata.get("calibrated", False)),
                    clf_backend=str(base_clf.metadata.get("model_type", "auto")),
                ).run(primary_full, ticker=primary_ticker, interval="1d", raise_on_insufficient_rows=False)
                if base_wf.get("status") == "ok":
                    base_wf_sharpe = float(base_wf["summary"]["mean_sharpe_ratio"])
            except Exception as exc:
                logger.warning(f"Baseline classifier evaluation failed ({exc}); treating baseline as unavailable.")
                has_base_clf = False
                base_clf_eval = None

        base_fc = PriceTrajectoryForecaster(
            forecast_horizon=14,
            model_path=self.models_dir / "dl_forecaster.pth",
            feature_schema=schema,
            device=device,
        )
        has_base_fc = base_fc.load_model()
        base_fc_eval: Optional[Dict[str, Any]] = None
        if has_base_fc:
            try:
                base_fc_eval = base_fc.evaluate_on_df(primary_holdout)
                if base_fc_eval.get("rmse") is None:
                    has_base_fc = False
            except Exception as exc:
                logger.warning(f"Baseline forecaster evaluation failed ({exc}); treating baseline as unavailable.")
                has_base_fc = False
                base_fc_eval = None

        has_base_rl = False
        base_rl_eval: Optional[Dict[str, Any]] = None
        if train_rl:
            base_rl = DQNTradingAgent(
                model_path=self.models_dir / "rl_dqn_agent.pth",
                feature_schema=schema,
                device=device,
            )
            has_base_rl = base_rl.load_model()
            if has_base_rl:
                try:
                    base_rl_eval = base_rl.evaluate_on_df(
                        primary_holdout, interval="1d", ticker=primary_ticker
                    )
                except Exception as exc:
                    logger.warning(f"Baseline RL evaluation failed ({exc}).")
                    has_base_rl = False

        # ── 2. Train staged candidate artifacts strictly on training slice ──────
        cand_clf = SignalClassifier(
            model_path=staging_dir / "signal_classifier.pkl",
            feature_schema=schema,
            labeling_mode="triple_barrier",
            backend="hist_gb",
            calibrate=True,
        )
        if len(train_frames) > 1:
            cand_clf.train_multi_asset(
                train_frames,
                forward_periods=5,
                interval="1d",
                save=True,
                extra_weights_by_ticker=extra_weights_by_ticker,
            )
        else:
            cand_clf.train(
                primary_train,
                forward_periods=5,
                ticker=primary_ticker,
                interval="1d",
                save=True,
                extra_sample_weights=primary_weights,
            )

        cand_clf_eval = cand_clf.evaluate_on_df(
            primary_holdout, forward_periods=5, interval="1d", ticker=primary_ticker
        )
        cand_wf = WalkForwardValidator(
            n_splits=wf_folds,
            feature_schema=schema,
            forward_periods=5,
            slippage=0.0005,
            execution="next_open",
            labeling_mode="triple_barrier",
            calibrate=True,
            clf_backend="hist_gb",
        ).run(primary_full, ticker=primary_ticker, interval="1d", raise_on_insufficient_rows=False)
        cand_wf_sharpe = (
            float(cand_wf["summary"]["mean_sharpe_ratio"])
            if cand_wf.get("status") == "ok"
            else float(cand_clf_eval["sharpe_ratio"])
        )

        cand_fc = PriceTrajectoryForecaster(
            forecast_horizon=14,
            model_path=staging_dir / "dl_forecaster.pth",
            feature_schema=schema,
            backend="auto",
            device=device,
        )
        cand_fc_train_meta = cand_fc.train(
            primary_train,
            ticker=primary_ticker,
            interval="1d",
            save=True,
        )
        cand_fc_eval = cand_fc.evaluate_on_df(primary_holdout)

        cand_rl_eval: Optional[Dict[str, Any]] = None
        if train_rl:
            cand_rl = DQNTradingAgent(
                model_path=staging_dir / "rl_dqn_agent.pth",
                feature_schema=schema,
                device=device,
            )
            cand_rl.train(
                primary_train,
                episodes=rl_episodes,
                ticker=primary_ticker,
                interval="1d",
                save=True,
            )
            cand_rl_eval = cand_rl.evaluate_on_df(
                primary_holdout, interval="1d", ticker=primary_ticker
            )

        # ── 3. Independent Non-Regression Gates (SPEC.md §3.3) ──────────────────
        base_sharpe = float(base_clf_eval["sharpe_ratio"]) if base_clf_eval else None
        cand_sharpe = float(cand_clf_eval["sharpe_ratio"])
        base_bal_acc = float(base_clf_eval["oos_balanced_accuracy"]) if base_clf_eval else None
        cand_bal_acc = float(cand_clf_eval["oos_balanced_accuracy"])

        if has_base_clf and base_clf_eval is not None:
            clf_wf_ok = True if base_wf_sharpe is None else (cand_wf_sharpe >= base_wf_sharpe)
            clf_gate_passed = (
                (cand_sharpe >= base_sharpe)
                and (cand_bal_acc >= base_bal_acc - 0.01)
                and clf_wf_ok
            )
        else:
            clf_gate_passed = True

        base_rmse = float(base_fc_eval["rmse"]) if base_fc_eval and base_fc_eval.get("rmse") is not None else None
        cand_rmse = float(cand_fc_eval["rmse"]) if cand_fc_eval.get("rmse") is not None else None
        base_da = (
            float(base_fc_eval["directional_accuracy_pct"])
            if base_fc_eval and base_fc_eval.get("directional_accuracy_pct") is not None
            else None
        )
        cand_da = (
            float(cand_fc_eval["directional_accuracy_pct"])
            if cand_fc_eval.get("directional_accuracy_pct") is not None
            else None
        )

        if has_base_fc and base_rmse is not None and cand_rmse is not None:
            da_ok = True if (base_da is None or cand_da is None) else (cand_da >= base_da - 1.0)
            fc_gate_passed = (cand_rmse <= base_rmse * 1.02) and da_ok
        else:
            fc_gate_passed = cand_rmse is not None

        rl_base_sharpe = float(base_rl_eval["sharpe_ratio"]) if base_rl_eval else None
        rl_cand_sharpe = float(cand_rl_eval["sharpe_ratio"]) if cand_rl_eval else None
        if train_rl:
            if has_base_rl and rl_base_sharpe is not None and rl_cand_sharpe is not None:
                clf_floor_ok = True if base_sharpe is None else (rl_cand_sharpe >= base_sharpe - 0.10)
                rl_gate_passed = (rl_cand_sharpe >= rl_base_sharpe) and clf_floor_ok
            elif rl_cand_sharpe is not None:
                rl_gate_passed = True if base_sharpe is None else (rl_cand_sharpe >= base_sharpe - 0.10)
            else:
                rl_gate_passed = False
        else:
            rl_gate_passed = True

        promoted = bool(clf_gate_passed and fc_gate_passed and rl_gate_passed)
        rollback_triggered = False
        error_msg: Optional[str] = None

        if promoted:
            staged_report = {
                "trained_at": utc_now_iso(),
                "promoted": True,
                "trigger_reason": trigger_reason,
                "ticker": "MULTI_ASSET" if len(train_frames) > 1 else primary_ticker,
                "tickers": list(train_frames.keys()),
                "primary_ticker": primary_ticker,
                "period": "max",
                "interval": "1d",
                "horizon": 14,
                "feature_schema": schema,
                "classifier": cand_clf.metadata,
                "forecaster": cand_fc_train_meta,
                "walk_forward": cand_wf.get("summary", {}),
            }
            (staging_dir / "training_metrics.json").write_text(
                json.dumps(staged_report, indent=2, default=str), encoding="utf-8"
            )
            try:
                self._atomic_promote_with_rollback(
                    staging_dir=staging_dir, backup_dir=backup_dir, train_rl=train_rl
                )
            except Exception as exc:
                promoted = False
                rollback_triggered = True
                error_msg = str(exc)

        # Clean staging directory regardless of pass/fail
        shutil.rmtree(staging_dir, ignore_errors=True)

        details = {
            "run_id": run_id,
            "tickers": list(train_frames.keys()),
            "primary_ticker": primary_ticker,
            "matched_error_rows": matched_error_rows,
            "gates": {
                "classifier_passed": clf_gate_passed,
                "forecaster_passed": fc_gate_passed,
                "rl_passed": rl_gate_passed,
            },
            "baseline_clf_eval": base_clf_eval,
            "candidate_clf_eval": cand_clf_eval,
            "baseline_wf_sharpe": base_wf_sharpe,
            "candidate_wf_sharpe": cand_wf_sharpe,
            "baseline_fc_eval": base_fc_eval,
            "candidate_fc_eval": cand_fc_eval,
            "baseline_rl_eval": base_rl_eval,
            "candidate_rl_eval": cand_rl_eval,
            "rollback_triggered": rollback_triggered,
            "error": error_msg,
        }

        self.store.log_model_update(
            trigger_reason=trigger_reason,
            settled_count=settled_count,
            baseline_sharpe=base_sharpe,
            candidate_sharpe=cand_sharpe,
            baseline_bal_acc=base_bal_acc,
            candidate_bal_acc=cand_bal_acc,
            baseline_rmse=base_rmse,
            candidate_rmse=cand_rmse,
            rl_baseline_sharpe=rl_base_sharpe,
            rl_candidate_sharpe=rl_cand_sharpe,
            promoted=1 if promoted else 0,
            details=details,
        )

        return {
            "status": "promoted" if promoted else ("rollback_failed" if rollback_triggered else "rejected_regression"),
            "promoted": promoted,
            "settled_count": settled_count,
            "baseline_sharpe": base_sharpe,
            "candidate_sharpe": cand_sharpe,
            "baseline_bal_acc": base_bal_acc,
            "candidate_bal_acc": cand_bal_acc,
            "baseline_rmse": base_rmse,
            "candidate_rmse": cand_rmse,
            "rl_baseline_sharpe": rl_base_sharpe,
            "rl_candidate_sharpe": rl_cand_sharpe,
            "details": details,
        }
