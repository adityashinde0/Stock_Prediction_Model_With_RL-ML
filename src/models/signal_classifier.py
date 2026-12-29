"""
Signal Classification Model
Trains a supervised ensemble classifier on technical indicator features to predict 5-class trading signals.
Outputs: Strong Sell (0), Sell (1), Neutral (2), Buy (3), Strong Buy (4) + Confidence Score.
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, log_loss

from src.config import FEATURE_SCHEMA_V1, MODELS_DIR, SIGNAL_LABELS, get_feature_cols
from src.models._integrity import (
    _SHA256_HEX_RE as _SHA256_HEX_RE,
    sha256_sidecar_path,
    verify_sha256_sidecar,
    write_sha256_sidecar as _write_sha256_sidecar,
)

# Adaptive Backend: Attempt to import XGBoost
XGBOOST_AVAILABLE = False
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SignalClassifier")


def _sha256_sidecar_path(artifact_path: Path) -> Path:
    return sha256_sidecar_path(artifact_path)


def _verify_sha256_sidecar(artifact_path: Path) -> bool:
    return verify_sha256_sidecar(artifact_path, log=logger)


class SignalClassifier:
    """
    Supervised classification engine for predicting multi-class trading action signals.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        feature_schema: str = FEATURE_SCHEMA_V1,
        labeling_mode: str = "quantile",
        tp_atr_mult: float = 1.5,
        sl_atr_mult: float = 1.5,
        backend: str = "auto",
        calibrate: bool = False,
        min_confidence_pct: float = 0.0,
        min_edge_pct: float = 0.0,
    ):
        if labeling_mode not in ("quantile", "triple_barrier"):
            raise ValueError(
                f"Unsupported labeling_mode '{labeling_mode}'. Expected 'quantile' or 'triple_barrier'."
            )
        if backend not in ("auto", "xgboost", "hist_gb", "random_forest"):
            raise ValueError(
                f"Unsupported backend '{backend}'. Expected 'auto', 'xgboost', 'hist_gb', or 'random_forest'."
            )
        self.model_path = Path(model_path) if model_path is not None else (MODELS_DIR / "signal_classifier.pkl")
        self.feature_schema = feature_schema
        self.feature_cols: List[str] = get_feature_cols(feature_schema)
        self.labeling_mode = labeling_mode
        self.tp_atr_mult = float(tp_atr_mult)
        self.sl_atr_mult = float(sl_atr_mult)
        self.backend = backend
        self.calibrate = bool(calibrate)
        self.min_confidence_pct = float(min_confidence_pct)
        self.min_edge_pct = float(min_edge_pct)
        self._temperature: float = 1.0
        self.model: Optional[Any] = None
        self.metadata: Dict[str, Any] = {}
        # Maps contiguous encoded labels (used by XGBoost when classes are missing) <-> original 0..4 labels
        self._label_to_encoded: Optional[Dict[int, int]] = None
        self._encoded_to_label: Optional[Dict[int, int]] = None

    @staticmethod
    def compute_sample_weights(n_samples: int, forward_periods: int = 5) -> np.ndarray:
        """
        Computes horizon-overlap uniqueness weights normalized to mean 1.0.
        Bars whose forward label windows overlap heavily with neighbors receive
        slightly lower weight, curbing overfitting on autocorrelated streaks.
        """
        if n_samples <= 0:
            return np.array([], dtype=np.float64)
        h = max(1, int(forward_periods))
        concurrency = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            end = min(n_samples, i + h)
            concurrency[i:end] += 1.0
        inv = np.where(concurrency > 0, 1.0 / concurrency, 1.0)
        mean_w = float(np.mean(inv))
        return inv / mean_w if mean_w > 0 else np.ones(n_samples, dtype=np.float64)

    @staticmethod
    def compute_triple_barrier_labels(
        df: pd.DataFrame,
        forward_periods: int = 5,
        tp_atr_mult: float = 1.5,
        sl_atr_mult: float = 1.5,
    ) -> pd.Series:
        """
        Volatility-scaled triple-barrier labeling mapped onto 5 SIGNAL_LABELS classes:
          - Upper TP barrier hit first  -> 4 (STRONG BUY)
          - Lower SL barrier hit first  -> 0 (STRONG SELL)
          - Vertical horizon expired    -> 3 (BUY) / 1 (SELL) if beyond ±0.5*vol else 2 (NEUTRAL)
        Uses High/Low when present, otherwise falls back to Adj Close.
        Trailing `forward_periods` bars are NaN (zero lookahead).
        """
        closes = df["Adj Close"].to_numpy(dtype=np.float64, copy=False)
        highs = (
            df["High"].to_numpy(dtype=np.float64, copy=False)
            if "High" in df.columns
            else closes
        )
        lows = (
            df["Low"].to_numpy(dtype=np.float64, copy=False)
            if "Low" in df.columns
            else closes
        )
        if "ATR_norm" in df.columns:
            atr_norm = df["ATR_norm"].to_numpy(dtype=np.float64, copy=False)
        else:
            pct_std = pd.Series(closes).pct_change().rolling(14).std().fillna(0.01).to_numpy()
            atr_norm = pct_std

        n = len(closes)
        labels = np.full(n, np.nan, dtype=np.float64)
        h = max(1, int(forward_periods))

        for i in range(n - h):
            entry = closes[i]
            if not np.isfinite(entry) or entry <= 0:
                continue
            vol = float(atr_norm[i]) if np.isfinite(atr_norm[i]) and atr_norm[i] > 0 else 0.01
            vol = max(vol, 0.002)
            upper = entry * (1.0 + tp_atr_mult * vol)
            lower = entry * (1.0 - sl_atr_mult * vol)

            hit = None
            for step in range(1, h + 1):
                hi = highs[i + step]
                lo = lows[i + step]
                hit_up = np.isfinite(hi) and hi >= upper
                hit_dn = np.isfinite(lo) and lo <= lower
                if hit_up and hit_dn:
                    # Ambiguous intra-bar touch: resolve conservatively using close direction
                    term = closes[i + step]
                    hit = 4 if term > entry else (0 if term < entry else 2)
                    break
                if hit_up:
                    hit = 4
                    break
                if hit_dn:
                    hit = 0
                    break

            if hit is not None:
                labels[i] = float(hit)
            else:
                end_px = closes[i + h]
                if not np.isfinite(end_px) or end_px <= 0:
                    continue
                ret = (end_px - entry) / entry
                if ret > 0.5 * vol:
                    labels[i] = 3.0
                elif ret < -0.5 * vol:
                    labels[i] = 1.0
                else:
                    labels[i] = 2.0

        return pd.Series(labels, index=df.index, name="Target")

    @staticmethod
    def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
        """Applies temperature scaling to probability rows safely."""
        t = max(0.25, min(float(temperature), 5.0))
        if abs(t - 1.0) < 1e-6:
            return probs
        clipped = np.clip(probs, 1e-7, 1.0)
        log_p = np.log(clipped) / t
        log_p = log_p - np.max(log_p, axis=-1, keepdims=True)
        exp_p = np.exp(log_p)
        return exp_p / np.sum(exp_p, axis=-1, keepdims=True)

    @classmethod
    def _fit_temperature(cls, probs: np.ndarray, y_true_encoded: np.ndarray) -> float:
        """Fits scalar temperature T minimizing NLL on a held-out chronological slice."""
        if len(probs) < 10 or len(np.unique(y_true_encoded)) < 2:
            return 1.0
        n_classes = probs.shape[1]
        best_t = 1.0
        best_nll = float("inf")
        for t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
            cal = cls._apply_temperature(probs, t)
            try:
                nll = float(log_loss(y_true_encoded, cal, labels=list(range(n_classes))))
            except Exception:
                continue
            if np.isfinite(nll) and nll < best_nll:
                best_nll = nll
                best_t = t
        return best_t

    def _apply_abstention_gate(self, pred_class: int, aligned_probs: Dict[str, float]) -> int:
        """
        Converts low-conviction directional predictions into NEUTRAL / HOLD (2)
        when confidence or directional probability margin is below configured thresholds.
        """
        if pred_class == 2:
            return 2
        if self.min_confidence_pct > 0.0:
            max_prob = max(aligned_probs.values()) if aligned_probs else 0.0
            if max_prob < self.min_confidence_pct:
                return 2
        if self.min_edge_pct > 0.0:
            bullish = aligned_probs.get("BUY", 0.0) + aligned_probs.get("STRONG BUY", 0.0)
            bearish = aligned_probs.get("SELL", 0.0) + aligned_probs.get("STRONG SELL", 0.0)
            if abs(bullish - bearish) < self.min_edge_pct:
                return 2
        return pred_class

    @staticmethod
    def compute_quantiles(forward_returns: pd.Series) -> Dict[str, float]:
        """Computes quantile thresholds strictly on a given series (e.g., training split)."""
        return {
            "q15": float(forward_returns.quantile(0.15)),
            "q40": float(forward_returns.quantile(0.40)),
            "q60": float(forward_returns.quantile(0.60)),
            "q85": float(forward_returns.quantile(0.85)),
        }

    def create_target_labels(
        self,
        df: pd.DataFrame,
        forward_periods: int = 5,
        quantiles: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Generates 5-class target labels based on forward N-period returns using quantile binning.
        Pass pre-computed training `quantiles` when labeling validation/test splits to prevent leakage.
        Preserves the input DataFrame index (e.g., DatetimeIndex).
        """
        data = df.copy()
        data["Forward_Return"] = data["Adj Close"].shift(-forward_periods) / data["Adj Close"] - 1.0
        data = data.dropna(subset=["Forward_Return"])

        if quantiles is None:
            quantiles = self.compute_quantiles(data["Forward_Return"])

        q15 = quantiles["q15"]
        q40 = quantiles["q40"]
        q60 = quantiles["q60"]
        q85 = quantiles["q85"]

        def classify_return(ret: float) -> int:
            if ret <= q15:
                return 0  # STRONG SELL
            elif ret <= q40:
                return 1  # SELL
            elif ret <= q60:
                return 2  # NEUTRAL / HOLD
            elif ret <= q85:
                return 3  # BUY
            return 4  # STRONG BUY

        data["Target"] = data["Forward_Return"].apply(classify_return)
        return data

    def _decode_class(self, raw_pred: int) -> int:
        if self._encoded_to_label is not None:
            return int(self._encoded_to_label.get(int(raw_pred), int(raw_pred)))
        return int(raw_pred)

    def _align_probabilities(self, probs: np.ndarray) -> Dict[str, float]:
        """Maps predicted probability vector onto all 5 SIGNAL_LABELS safely."""
        aligned = {label: 0.0 for label in SIGNAL_LABELS.values()}
        classes = getattr(self.model, "classes_", range(len(probs)))
        for cls_raw, prob in zip(classes, probs):
            cls_idx = self._decode_class(int(cls_raw))
            if cls_idx in SIGNAL_LABELS:
                aligned[SIGNAL_LABELS[cls_idx]] = round(float(prob) * 100.0, 2)
        return aligned

    def _validate_features(
        self,
        df: pd.DataFrame,
        context: str,
        allow_nan: bool = False,
    ) -> None:
        """Validates presence and finiteness of `self.feature_cols`."""
        missing_cols = [c for c in self.feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")
        try:
            values = df[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Non-numeric values detected in feature columns for {context}: {exc}"
            ) from exc
        if allow_nan:
            if np.isinf(values).any():
                raise ValueError(
                    f"Non-finite (±inf) values detected in feature columns for {context}."
                )
        else:
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite (NaN or Inf) values detected in feature columns for {context}."
                )

    def train(
        self,
        df: pd.DataFrame,
        forward_periods: int = 5,
        ticker: str = "",
        interval: str = "1d",
        save: bool = True,
        extra_sample_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Trains the classifier chronologically on historical feature vectors.
        Quantile target thresholds are fitted strictly on the training split to prevent leakage.
        """
        logger.info("Generating target labels and preparing training dataset...")

        if df is None or df.empty:
            raise ValueError("Cannot train SignalClassifier on an empty DataFrame.")

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        self._validate_features(df, context="SignalClassifier.train", allow_nan=True)

        # Compute forward returns (and optional triple-barrier labels), drop NaNs preserving index
        raw = df.copy()
        if extra_sample_weights is not None:
            if isinstance(extra_sample_weights, pd.Series):
                ew_arr = extra_sample_weights.reindex(raw.index).fillna(1.0).to_numpy(dtype=np.float64)
            else:
                ew_arr = np.asarray(extra_sample_weights, dtype=np.float64)
                if len(ew_arr) != len(raw):
                    raise ValueError(
                        f"extra_sample_weights length ({len(ew_arr)}) must match df length ({len(raw)})."
                    )
            raw["_extra_weight"] = ew_arr

        raw["Forward_Return"] = raw["Adj Close"].shift(-forward_periods) / raw["Adj Close"] - 1.0
        if self.labeling_mode == "triple_barrier":
            raw["Barrier_Target"] = self.compute_triple_barrier_labels(
                raw,
                forward_periods=forward_periods,
                tp_atr_mult=self.tp_atr_mult,
                sl_atr_mult=self.sl_atr_mult,
            )
            raw = raw.dropna(subset=["Forward_Return", "Barrier_Target"] + self.feature_cols)
        else:
            raw = raw.dropna(subset=["Forward_Return"] + self.feature_cols)

        if len(raw) < 20:
            raise ValueError(f"Too few labeled rows ({len(raw)}) to train SignalClassifier.")

        if not np.isfinite(raw["Forward_Return"].to_numpy(dtype=np.float64, copy=False)).all():
            raise ValueError("Non-finite forward returns detected in SignalClassifier.train.")

        # Chronological 80/20 split BEFORE computing quantile thresholds,
        # reserving a forward_periods purge gap so training labels never peek into test_df.
        split_idx = max(1, int(len(raw) * 0.8))
        safe_train_end = (
            max(15, split_idx - forward_periods)
            if split_idx > forward_periods + 15
            else split_idx
        )
        train_df = raw.iloc[:safe_train_end].copy()
        test_df = raw.iloc[split_idx:].copy()
        train_extra_w = (
            train_df.pop("_extra_weight").to_numpy(dtype=np.float64)
            if "_extra_weight" in train_df.columns
            else None
        )
        if "_extra_weight" in test_df.columns:
            test_df.pop("_extra_weight")
        return self._fit_from_splits(
            train_df=train_df,
            test_df=test_df,
            forward_periods=forward_periods,
            ticker=ticker or "UNKNOWN",
            interval=interval,
            save=save,
            extra_sample_weights=train_extra_w,
        )

    def train_multi_asset(
        self,
        frames_by_ticker: Dict[str, pd.DataFrame],
        forward_periods: int = 5,
        interval: str = "1d",
        train_ratio: float = 0.8,
        save: bool = True,
        extra_weights_by_ticker: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Trains a single scale-invariant classifier across multiple assets without
        cross-asset target shift leakage or interleaved chronological sorting.
        Each asset computes its own Forward_Return and purge gap before pooling.
        """
        if not frames_by_ticker:
            raise ValueError("frames_by_ticker must not be empty.")
        if not (0.5 <= train_ratio < 1.0):
            raise ValueError("train_ratio must be in [0.5, 1.0).")

        train_parts: List[pd.DataFrame] = []
        test_parts: List[pd.DataFrame] = []
        extra_weight_parts: List[np.ndarray] = []
        included_assets: List[str] = []

        for sym, df in frames_by_ticker.items():
            if df is None or df.empty:
                continue
            ordered = df.sort_index() if not df.index.is_monotonic_increasing else df
            self._validate_features(ordered, context=f"SignalClassifier.train_multi_asset[{sym}]", allow_nan=True)

            raw = ordered.copy()
            sym_weights = (extra_weights_by_ticker or {}).get(sym)
            if sym_weights is not None:
                if isinstance(sym_weights, pd.Series):
                    ew_arr = sym_weights.reindex(raw.index).fillna(1.0).to_numpy(dtype=np.float64)
                else:
                    ew_arr = np.asarray(sym_weights, dtype=np.float64)
                    if len(ew_arr) != len(raw):
                        raise ValueError(
                            f"extra_weights_by_ticker[{sym}] length ({len(ew_arr)}) != df length ({len(raw)})."
                        )
                raw["_extra_weight"] = ew_arr
            elif extra_weights_by_ticker is not None:
                raw["_extra_weight"] = np.ones(len(raw), dtype=np.float64)

            raw["Forward_Return"] = raw["Adj Close"].shift(-forward_periods) / raw["Adj Close"] - 1.0
            if self.labeling_mode == "triple_barrier":
                raw["Barrier_Target"] = self.compute_triple_barrier_labels(
                    raw,
                    forward_periods=forward_periods,
                    tp_atr_mult=self.tp_atr_mult,
                    sl_atr_mult=self.sl_atr_mult,
                )
                raw = raw.dropna(subset=["Forward_Return", "Barrier_Target"] + self.feature_cols)
            else:
                raw = raw.dropna(subset=["Forward_Return"] + self.feature_cols)
            if len(raw) < 20:
                continue
            if not np.isfinite(raw["Forward_Return"].to_numpy(dtype=np.float64, copy=False)).all():
                raise ValueError(f"Non-finite forward returns detected for asset '{sym}'.")

            split_idx = max(1, int(len(raw) * train_ratio))
            safe_train_end = (
                max(15, split_idx - forward_periods)
                if split_idx > forward_periods + 15
                else split_idx
            )
            tr_part = raw.iloc[:safe_train_end].copy()
            te_part = raw.iloc[split_idx:].copy()
            if "_extra_weight" in tr_part.columns:
                extra_weight_parts.append(tr_part.pop("_extra_weight").to_numpy(dtype=np.float64))
                te_part.pop("_extra_weight", None)
            train_parts.append(tr_part)
            test_parts.append(te_part)
            included_assets.append(sym)

        if not train_parts or not test_parts:
            raise ValueError("No assets had sufficient labeled rows (>= 20) for multi-asset training.")

        train_df = pd.concat(train_parts, axis=0, ignore_index=True)
        test_df = pd.concat(test_parts, axis=0, ignore_index=True)
        pooled_extra_w = (
            np.concatenate(extra_weight_parts, axis=0) if extra_weight_parts else None
        )
        result = self._fit_from_splits(
            train_df=train_df,
            test_df=test_df,
            forward_periods=forward_periods,
            ticker="MULTI_ASSET",
            interval=interval,
            save=False,
            extra_sample_weights=pooled_extra_w,
        )
        self.metadata["trained_assets"] = included_assets
        if save:
            self.save_model()
        return result

    def _fit_from_splits(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        forward_periods: int,
        ticker: str,
        interval: str,
        save: bool,
        extra_sample_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fits model and quantile thresholds strictly on ``train_df``, evaluates on ``test_df``."""
        quantiles = self.compute_quantiles(train_df["Forward_Return"])
        if self.labeling_mode == "triple_barrier" and "Barrier_Target" in train_df.columns:
            train_y = train_df["Barrier_Target"].astype(int)
            test_y = test_df["Barrier_Target"].astype(int)
        else:
            # Apply train quantiles to both splits (using precomputed Forward_Return directly)
            q15, q40, q60, q85 = quantiles["q15"], quantiles["q40"], quantiles["q60"], quantiles["q85"]

            def _bin(ret: float) -> int:
                if ret <= q15:
                    return 0
                if ret <= q40:
                    return 1
                if ret <= q60:
                    return 2
                if ret <= q85:
                    return 3
                return 4

            train_y = train_df["Forward_Return"].apply(_bin).astype(int)
            test_y = test_df["Forward_Return"].apply(_bin).astype(int)

        X_train = train_df[self.feature_cols]
        X_test = test_df[self.feature_cols]
        sample_weights = self.compute_sample_weights(len(X_train), forward_periods=forward_periods)
        if extra_sample_weights is not None:
            ew = np.asarray(extra_sample_weights, dtype=np.float64)
            if len(ew) != len(X_train):
                raise ValueError(
                    f"extra_sample_weights length ({len(ew)}) must match train_df length ({len(X_train)})."
                )
            ew = np.where(np.isfinite(ew) & (ew > 0.0), ew, 1.0)
            sample_weights = np.clip(sample_weights * ew, 0.5, 1.5)
            mean_w = float(np.mean(sample_weights))
            if mean_w > 0.0:
                sample_weights = sample_weights / mean_w

        unique_classes = sorted(train_y.unique().tolist())
        expected_classes = [0, 1, 2, 3, 4]
        if unique_classes != expected_classes:
            self._label_to_encoded = {c: i for i, c in enumerate(unique_classes)}
            self._encoded_to_label = {i: c for i, c in enumerate(unique_classes)}
            y_train_fit = train_y.map(self._label_to_encoded)
        else:
            self._label_to_encoded = None
            self._encoded_to_label = None
            y_train_fit = train_y

        # Optional chronological calibration tail carved out strictly from end of training split
        X_fit, y_fit, w_fit = X_train, y_train_fit, sample_weights
        X_cal, y_cal = None, None
        if self.calibrate and len(X_train) >= 80:
            cal_size = max(20, int(len(X_train) * 0.15))
            fit_end = max(30, len(X_train) - cal_size - forward_periods)
            if fit_end >= 30 and (len(X_train) - (fit_end + forward_periods)) >= 15:
                cal_start = fit_end + forward_periods
                X_fit = X_train.iloc[:fit_end]
                y_fit = y_train_fit.iloc[:fit_end]
                w_fit = sample_weights[:fit_end]
                X_cal = X_train.iloc[cal_start:]
                y_cal = y_train_fit.iloc[cal_start:]
                # Ensure calibration slice covers only classes present in y_fit
                fit_classes = set(y_fit.unique().tolist())
                if len(fit_classes) < len(unique_classes):
                    X_fit, y_fit, w_fit = X_train, y_train_fit, sample_weights
                    X_cal, y_cal = None, None

        use_backend = self.backend
        if use_backend == "auto":
            use_backend = "xgboost" if XGBOOST_AVAILABLE else "hist_gb"
        elif use_backend == "xgboost" and not XGBOOST_AVAILABLE:
            logger.warning("XGBoost requested but unavailable; falling back to hist_gb.")
            use_backend = "hist_gb"

        if use_backend == "xgboost":
            logger.info("Training XGBoost Classifier...")
            model_type = "xgboost"
            self.model = XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.5,
                random_state=42,
                eval_metric="mlogloss",
            )
            self.model.fit(X_fit, y_fit, sample_weight=w_fit)
        elif use_backend == "hist_gb":
            logger.info("Training Regularized HistGradientBoosting Classifier...")
            model_type = "hist_gb"
            self.model = HistGradientBoostingClassifier(
                max_iter=180,
                max_depth=4,
                learning_rate=0.04,
                min_samples_leaf=min(20, max(5, len(X_fit) // 12)),
                l2_regularization=1.0,
                random_state=42,
            )
            self.model.fit(X_fit, y_fit, sample_weight=w_fit)
        else:
            logger.info("Training RandomForest Classifier...")
            model_type = "random_forest"
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=8,
                min_samples_leaf=max(2, min(8, len(X_fit) // 40)),
                random_state=42,
                n_jobs=1,
            )
            self.model.fit(X_fit, y_fit, sample_weight=w_fit)

        # Fit temperature scaling on held-out chronological calibration slice
        self._temperature = 1.0
        if X_cal is not None and y_cal is not None:
            cal_probs = self.model.predict_proba(X_cal)
            self._temperature = self._fit_temperature(cal_probs, y_cal.to_numpy(dtype=int))

        # Evaluate on strictly out-of-sample chronological holdout split
        raw_probs_test = self.model.predict_proba(X_test)
        cal_probs_test = self._apply_temperature(raw_probs_test, self._temperature)
        classes_arr = np.asarray(getattr(self.model, "classes_", range(cal_probs_test.shape[1])))
        raw_preds = classes_arr[np.argmax(cal_probs_test, axis=1)]
        preds = np.array([self._decode_class(int(p)) for p in raw_preds])
        acc = float(accuracy_score(test_y, preds))
        bal_acc = float(balanced_accuracy_score(test_y, preds))
        report = classification_report(test_y, preds, output_dict=True, zero_division=0)

        oos_ll: Optional[float] = None
        try:
            encoded_test_y = (
                test_y.map(self._label_to_encoded).dropna().astype(int)
                if self._label_to_encoded is not None
                else test_y
            )
            if len(encoded_test_y) == len(test_y):
                oos_ll = round(
                    float(
                        log_loss(
                            encoded_test_y,
                            cal_probs_test,
                            labels=list(range(cal_probs_test.shape[1])),
                        )
                    ),
                    4,
                )
        except Exception:
            oos_ll = None

        self.metadata = {
            "model_type": model_type,
            "feature_schema": self.feature_schema,
            "labeling_mode": self.labeling_mode,
            "calibrated": self.calibrate and (X_cal is not None),
            "temperature": round(self._temperature, 4),
            "min_confidence_pct": self.min_confidence_pct,
            "min_edge_pct": self.min_edge_pct,
            "trained_ticker": ticker or "UNKNOWN",
            "trained_interval": interval,
            "oos_accuracy": round(acc, 4),
            "oos_balanced_accuracy": round(bal_acc, 4),
            "oos_log_loss": oos_ll,
            "forward_periods": forward_periods,
            "quantiles": quantiles,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }

        logger.info(
            f"Model Training Complete ({model_type} | {self.labeling_mode}) | "
            f"OOS Acc: {acc:.2%} | Bal Acc: {bal_acc:.2%} | Temp: {self._temperature:.2f}"
        )

        if save:
            self.save_model()

        return {"accuracy": acc, "classification_report": report, "metadata": self.metadata}

    def save_model(self) -> None:
        """Persists trained classifier, metadata, and SHA-256 sidecar to disk."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "features": self.feature_cols,
            "metadata": self.metadata,
            "label_to_encoded": self._label_to_encoded,
            "encoded_to_label": self._encoded_to_label,
            "temperature": self._temperature,
            "labeling_mode": self.labeling_mode,
            "min_confidence_pct": self.min_confidence_pct,
            "min_edge_pct": self.min_edge_pct,
        }
        with open(self.model_path, "wb") as f:
            pickle.dump(payload, f)
        _write_sha256_sidecar(self.model_path)
        logger.info(f"Saved signal classifier to -> {self.model_path}")

    def load_model(self) -> bool:
        """Loads saved model weights from disk after fail-closed SHA-256 verification."""
        if not self.model_path.exists():
            logger.warning(f"No trained model found at {self.model_path}.")
            return False

        if not _verify_sha256_sidecar(self.model_path):
            return False

        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            requested_schema = self.feature_schema
            loaded_metadata = dict(data.get("metadata", {}))
            loaded_schema = loaded_metadata.get("feature_schema", FEATURE_SCHEMA_V1)
            if loaded_schema != requested_schema:
                logger.warning(
                    f"SignalClassifier checkpoint schema '{loaded_schema}' differs from "
                    f"requested '{requested_schema}'; adopting checkpoint schema '{loaded_schema}'."
                )
            self.model = data["model"]
            self.feature_cols = list(data["features"])
            self.metadata = loaded_metadata
            self.feature_schema = loaded_schema
            self._label_to_encoded = data.get("label_to_encoded")
            self._encoded_to_label = data.get("encoded_to_label")
            self._temperature = float(data.get("temperature", loaded_metadata.get("temperature", 1.0)))
            self.labeling_mode = str(
                data.get("labeling_mode", loaded_metadata.get("labeling_mode", "quantile"))
            )
            self.min_confidence_pct = float(
                data.get("min_confidence_pct", loaded_metadata.get("min_confidence_pct", self.min_confidence_pct))
            )
            self.min_edge_pct = float(
                data.get("min_edge_pct", loaded_metadata.get("min_edge_pct", self.min_edge_pct))
            )
            logger.info("Model loaded successfully from disk.")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def predict_series(self, df: pd.DataFrame) -> pd.Series:
        """
        Generates predicted signal classes (0..4) for every row in `df`.
        Useful for honest out-of-sample backtesting (instead of oracle target labels).
        """
        if df is None or df.empty:
            raise ValueError("Cannot predict signals on an empty DataFrame.")

        if self.model is None:
            if not self.load_model():
                logger.warning("No model loaded. Automatically training in-memory on provided data...")
                self.train(df, save=False)

        self._validate_features(df, context="SignalClassifier.predict_series", allow_nan=False)

        raw_probs = self.model.predict_proba(df[self.feature_cols])
        cal_probs = self._apply_temperature(raw_probs, self._temperature)
        classes_arr = np.asarray(getattr(self.model, "classes_", range(cal_probs.shape[1])))
        decoded: List[int] = []
        for row_probs in cal_probs:
            raw_pred = int(classes_arr[int(np.argmax(row_probs))])
            pred_class = self._decode_class(raw_pred)
            if self.min_confidence_pct > 0.0 or self.min_edge_pct > 0.0:
                aligned = self._align_probabilities(row_probs)
                pred_class = self._apply_abstention_gate(pred_class, aligned)
            decoded.append(pred_class)
        return pd.Series(decoded, index=df.index, name="Signal")

    def predict_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predicts the trading signal and calibrated confidence score for the latest market timestamp.
        Applies optional confidence/edge abstention gating to avoid low-conviction whipsaw trades.
        """
        if df is None or df.empty:
            raise ValueError("Cannot predict signal on an empty DataFrame.")

        if self.model is None:
            if not self.load_model():
                logger.warning("No model loaded. Automatically training in-memory on provided data...")
                self.train(df, save=False)

        self._validate_features(df, context="SignalClassifier.predict_signal", allow_nan=False)

        latest_features = df[self.feature_cols].iloc[[-1]]

        raw_probs = self.model.predict_proba(latest_features)
        probs = self._apply_temperature(raw_probs, self._temperature)[0]
        classes_arr = np.asarray(getattr(self.model, "classes_", range(len(probs))))
        raw_pred = int(classes_arr[int(np.argmax(probs))])
        pred_class = self._decode_class(raw_pred)
        aligned_probs = self._align_probabilities(probs)
        pred_class = self._apply_abstention_gate(pred_class, aligned_probs)
        confidence = float(np.max(probs)) * 100.0
        signal_label = SIGNAL_LABELS.get(pred_class, "NEUTRAL / HOLD")

        return {
            "signal_class": pred_class,
            "signal_label": signal_label,
            "confidence_score": round(confidence, 2),
            "class_probabilities": aligned_probs,
        }

    def evaluate_on_df(
        self,
        test_df: pd.DataFrame,
        forward_periods: int = 5,
        interval: str = "1d",
        ticker: str = "",
        slippage: float = 0.0005,
        execution: str = "next_open",
    ) -> Dict[str, Any]:
        """
        Evaluates an already-loaded/trained classifier checkpoint on a strict
        chronological holdout DataFrame without retraining.
        """
        if self.model is None:
            raise RuntimeError("SignalClassifier is not trained or loaded.")
        if test_df is None or test_df.empty:
            raise ValueError("Cannot evaluate SignalClassifier on an empty DataFrame.")

        from src.backtester.metrics import StrategyBacktester

        work = test_df.sort_index() if not test_df.index.is_monotonic_increasing else test_df.copy()
        self._validate_features(work, context="SignalClassifier.evaluate_on_df", allow_nan=False)

        preds_series = self.predict_series(work)
        work["Signal"] = preds_series
        bt = StrategyBacktester(slippage=slippage, execution=execution)
        bt_metrics = bt.run_backtest(
            work, signal_column="Signal", interval=interval, ticker=ticker
        )

        work["Forward_Return"] = work["Adj Close"].shift(-forward_periods) / work["Adj Close"] - 1.0
        if self.labeling_mode == "triple_barrier":
            work["Target"] = self.compute_triple_barrier_labels(
                work,
                forward_periods=forward_periods,
                tp_atr_mult=self.tp_atr_mult,
                sl_atr_mult=self.sl_atr_mult,
            )
            labeled = work.dropna(subset=["Forward_Return", "Target"])
        else:
            labeled = work.dropna(subset=["Forward_Return"])
            if not labeled.empty:
                quantiles = self.metadata.get("quantiles") or self.compute_quantiles(
                    labeled["Forward_Return"]
                )
                q15, q40, q60, q85 = (
                    quantiles["q15"],
                    quantiles["q40"],
                    quantiles["q60"],
                    quantiles["q85"],
                )

                def _bin(ret: float) -> int:
                    if ret <= q15:
                        return 0
                    if ret <= q40:
                        return 1
                    if ret <= q60:
                        return 2
                    if ret <= q85:
                        return 3
                    return 4

                labeled = labeled.copy()
                labeled["Target"] = labeled["Forward_Return"].apply(_bin).astype(int)

        oos_acc = 0.0
        oos_bal_acc = 0.0
        hit_rate: Optional[float] = None
        if not labeled.empty:
            y_true = labeled["Target"].astype(int).to_numpy()
            y_pred = labeled["Signal"].astype(int).to_numpy()
            oos_acc = round(float(accuracy_score(y_true, y_pred)), 4)
            oos_bal_acc = round(float(balanced_accuracy_score(y_true, y_pred)), 4)
            active = y_pred != 2
            if np.any(active):
                rets = labeled["Forward_Return"].to_numpy(dtype=np.float64)
                hits = (np.isin(y_pred[active], [3, 4]) & (rets[active] > 0.0)) | (
                    np.isin(y_pred[active], [0, 1]) & (rets[active] < 0.0)
                )
                hit_rate = round(float(np.mean(hits)) * 100.0, 2)

        return {
            "n_eval": int(len(work)),
            "n_labeled": int(len(labeled)),
            "oos_accuracy": oos_acc,
            "oos_balanced_accuracy": oos_bal_acc,
            "directional_hit_rate_pct": hit_rate,
            **bt_metrics,
        }


# --- Standalone Verification Block ---
if __name__ == "__main__":
    from src.data.fetcher import MarketDataFetcher
    from src.data.indicators import TechnicalIndicatorEngine

    logger.info("Fetching verification dataset...")
    raw_df = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="2y", interval="1d")
    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval="1d", ticker="BTC-USD"
    )

    classifier = SignalClassifier()
    train_metrics = classifier.train(processed_df, ticker="BTC-USD", interval="1d")

    latest_signal = classifier.predict_signal(processed_df)
    print("\n--- Signal Classifier Verification Result ---")
    print(f"Predicted Signal   : {latest_signal['signal_label']}")
    print(f"Confidence Score   : {latest_signal['confidence_score']}%")
    print(f"Class Probabilities: {latest_signal['class_probabilities']}")
