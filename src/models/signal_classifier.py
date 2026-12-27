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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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
    ):
        self.model_path = Path(model_path) if model_path is not None else (MODELS_DIR / "signal_classifier.pkl")
        self.feature_schema = feature_schema
        self.feature_cols: List[str] = get_feature_cols(feature_schema)
        self.model: Optional[Any] = None
        self.metadata: Dict[str, Any] = {}
        # Maps contiguous encoded labels (used by XGBoost when classes are missing) <-> original 0..4 labels
        self._label_to_encoded: Optional[Dict[int, int]] = None
        self._encoded_to_label: Optional[Dict[int, int]] = None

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

        # Compute forward returns first, drop trailing/warm-up NaNs while preserving index
        raw = df.copy()
        raw["Forward_Return"] = raw["Adj Close"].shift(-forward_periods) / raw["Adj Close"] - 1.0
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
        return self._fit_from_splits(
            train_df=train_df,
            test_df=test_df,
            forward_periods=forward_periods,
            ticker=ticker or "UNKNOWN",
            interval=interval,
            save=save,
        )

    def train_multi_asset(
        self,
        frames_by_ticker: Dict[str, pd.DataFrame],
        forward_periods: int = 5,
        interval: str = "1d",
        train_ratio: float = 0.8,
        save: bool = True,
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
        included_assets: List[str] = []

        for sym, df in frames_by_ticker.items():
            if df is None or df.empty:
                continue
            ordered = df.sort_index() if not df.index.is_monotonic_increasing else df
            self._validate_features(ordered, context=f"SignalClassifier.train_multi_asset[{sym}]", allow_nan=True)

            raw = ordered.copy()
            raw["Forward_Return"] = raw["Adj Close"].shift(-forward_periods) / raw["Adj Close"] - 1.0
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
            train_parts.append(raw.iloc[:safe_train_end].copy())
            test_parts.append(raw.iloc[split_idx:].copy())
            included_assets.append(sym)

        if not train_parts or not test_parts:
            raise ValueError("No assets had sufficient labeled rows (>= 20) for multi-asset training.")

        train_df = pd.concat(train_parts, axis=0, ignore_index=True)
        test_df = pd.concat(test_parts, axis=0, ignore_index=True)
        result = self._fit_from_splits(
            train_df=train_df,
            test_df=test_df,
            forward_periods=forward_periods,
            ticker="MULTI_ASSET",
            interval=interval,
            save=False,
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
    ) -> Dict[str, Any]:
        """Fits model and quantile thresholds strictly on ``train_df``, evaluates on ``test_df``."""
        quantiles = self.compute_quantiles(train_df["Forward_Return"])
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

        if XGBOOST_AVAILABLE:
            logger.info("Training XGBoost Classifier...")
            model_type = "xgboost"
            self.model = XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                eval_metric="mlogloss",
            )
        else:
            logger.info("XGBoost unavailable. Training RandomForest Classifier...")
            model_type = "random_forest"
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=8,
                random_state=42,
                n_jobs=1,
            )

        self.model.fit(X_train, y_train_fit)

        # Evaluate on strictly out-of-sample chronological holdout split
        raw_preds = self.model.predict(X_test)
        preds = np.array([self._decode_class(int(p)) for p in raw_preds])
        acc = float(accuracy_score(test_y, preds))
        report = classification_report(test_y, preds, output_dict=True, zero_division=0)

        self.metadata = {
            "model_type": model_type,
            "feature_schema": self.feature_schema,
            "trained_ticker": ticker or "UNKNOWN",
            "trained_interval": interval,
            "oos_accuracy": round(acc, 4),
            "forward_periods": forward_periods,
            "quantiles": quantiles,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }

        logger.info(
            f"Model Training Complete ({model_type}) | Out-of-Sample Accuracy: {acc:.2%}"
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

        raw_preds = self.model.predict(df[self.feature_cols])
        decoded = [self._decode_class(int(p)) for p in raw_preds]
        return pd.Series(decoded, index=df.index, name="Signal")

    def predict_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predicts the trading signal and confidence score for the latest market timestamp.
        """
        if df is None or df.empty:
            raise ValueError("Cannot predict signal on an empty DataFrame.")

        if self.model is None:
            if not self.load_model():
                logger.warning("No model loaded. Automatically training in-memory on provided data...")
                self.train(df, save=False)

        self._validate_features(df, context="SignalClassifier.predict_signal", allow_nan=False)

        latest_features = df[self.feature_cols].iloc[[-1]]

        raw_pred = int(self.model.predict(latest_features)[0])
        pred_class = self._decode_class(raw_pred)
        probs = self.model.predict_proba(latest_features)[0]
        confidence = float(np.max(probs)) * 100.0
        signal_label = SIGNAL_LABELS.get(pred_class, "NEUTRAL / HOLD")

        return {
            "signal_class": pred_class,
            "signal_label": signal_label,
            "confidence_score": round(confidence, 2),
            "class_probabilities": self._align_probabilities(probs),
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
