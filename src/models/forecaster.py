"""
Price Trajectory Forecaster Module
Adaptive deep learning forecaster using a Bidirectional LSTM with
Temporal Self-Attention, Monte Carlo Dropout, and split-conformal calibration.
Falls back gracefully to a scikit-learn MultiOutputRegressor ensemble
if PyTorch training fails or is unavailable on the host machine.
"""

import logging
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_SCHEMA_V1,
    MODELS_DIR,
    get_feature_cols,
    is_crypto_ticker,
)
from src.models._integrity import (
    _SHA256_HEX_RE as _SHA256_HEX_RE,
    sha256_sidecar_path,
    verify_sha256_sidecar,
    write_sha256_sidecar as _write_sha256_sidecar,
)
from src.models.bilstm_arch import TORCH_AVAILABLE, _BiLSTMAttentionForecaster

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PriceForecaster")


def _sha256_sidecar_path(artifact_path: Path) -> Path:
    return sha256_sidecar_path(artifact_path)


def _verify_sha256_sidecar(artifact_path: Path) -> bool:
    return verify_sha256_sidecar(artifact_path, log=logger)

_INTERVAL_TO_TIMEDELTA = {
    "1m": pd.Timedelta(minutes=1),
    "2m": pd.Timedelta(minutes=2),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "60m": pd.Timedelta(hours=1),
    "90m": pd.Timedelta(minutes=90),
    "1h": pd.Timedelta(hours=1),
    "1d": pd.Timedelta(days=1),
    "1wk": pd.Timedelta(weeks=1),
    "1mo": pd.Timedelta(days=30),
}


def _set_seed(seed: int = 42) -> None:
    """Sets deterministic seeds for reproducible DL training."""
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _build_scaler_from_stats(stats: Dict[str, Any]) -> StandardScaler:
    """Reconstructs a fitted StandardScaler safely from plain numeric arrays."""
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(stats["scale"], dtype=np.float64)
    scaler.var_ = np.asarray(stats["var"], dtype=np.float64)
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.n_samples_seen_ = int(stats.get("n_samples_seen", 1))
    return scaler


def compute_conformal_quantile(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    y_pred_std: np.ndarray,
    alpha: float = 0.20,
    min_scale: float = 1.5,
) -> float:
    """
    Split-conformal calibration factor on validation residuals.

    Computes the (1 - alpha) empirical quantile of normalized absolute errors
    |y - mean| / max(std, eps), bounded below by `min_scale` (default 1.5σ).
    """
    if y_true.size == 0 or y_true.shape != y_pred_mean.shape:
        return float(min_scale)

    eps = 1e-4
    denom = np.maximum(y_pred_std, eps)
    scores = np.abs(y_true - y_pred_mean) / denom
    flat = scores[np.isfinite(scores)]
    if flat.size == 0:
        return float(min_scale)

    n = flat.size
    q_level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
    raw_q = float(np.quantile(flat, q_level))
    return round(float(max(min_scale, min(raw_q, 6.0))), 4)


class PriceTrajectoryForecaster:
    """
    Adaptive multi-step forecasting engine.

    Primary backend : PyTorch BiLSTM + Temporal Self-Attention + MC Dropout.
    Fallback backend: scikit-learn MultiOutputRegressor (RandomForest).
    """

    SEQ_LEN = 60
    BATCH_SIZE = 32
    MAX_EPOCHS = 150
    LR = 8e-4
    WEIGHT_DECAY = 5e-4
    PATIENCE = 15
    MC_PASSES = 20
    SIGMA_SCALE = 1.5
    CONFORMAL_ALPHA = 0.20  # targets ~80% empirical coverage
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    DROPOUT = 0.4

    def __init__(
        self,
        forecast_horizon: int = 14,
        model_path: Optional[Path] = None,
        feature_schema: str = FEATURE_SCHEMA_V1,
        backend: str = "auto",
        normalize_targets: bool = False,
        device: str = "auto",
    ):
        if backend not in ("auto", "dl", "quantile_gb", "sklearn"):
            raise ValueError(
                f"Unsupported forecaster backend '{backend}'. "
                "Expected 'auto', 'dl', 'quantile_gb', or 'sklearn'."
            )
        norm_device = str(device or "auto").strip().lower()
        if norm_device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError(
                f"Unsupported device '{device}'. Expected 'auto', 'cpu', 'cuda', or 'mps'."
            )
        self.forecast_horizon = forecast_horizon
        self.model_path = (
            Path(model_path) if model_path is not None else (MODELS_DIR / "dl_forecaster.pth")
        )
        self.sklearn_path = (
            self.model_path.with_suffix(".pkl")
            if model_path is not None
            else (MODELS_DIR / "price_forecaster.pkl")
        )

        self.feature_schema = feature_schema
        self.feature_cols: List[str] = get_feature_cols(feature_schema)
        self.preferred_backend = backend
        self.normalize_targets = bool(normalize_targets)
        self.requested_device = norm_device
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self._backend: str = "none"
        self._device: Optional[Any] = None
        self._conformal_scale: float = self.SIGMA_SCALE
        self._model_config: Dict[str, Any] = {
            "hidden_size": min(64, self.HIDDEN_SIZE),
            "num_layers": self.NUM_LAYERS,
            "dropout": self.DROPOUT,
        }
        self.metadata: Dict[str, Any] = {}

    @staticmethod
    def _estimate_bar_vol(df: pd.DataFrame) -> np.ndarray:
        """Estimates positive per-bar volatility scale (ATR_norm fallback to rolling return std)."""
        if "ATR_norm" in df.columns:
            vol = df["ATR_norm"].to_numpy(dtype=np.float64, copy=False)
        else:
            vol = (
                df["Adj Close"]
                .pct_change()
                .rolling(14)
                .std()
                .fillna(0.01)
                .to_numpy(dtype=np.float64)
            )
        return np.clip(np.where(np.isfinite(vol) & (vol > 0), vol, 0.01), 0.002, 0.25)

    def _get_device(self) -> "torch.device":
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")
        req = getattr(self, "requested_device", "auto")
        if req == "cpu":
            return torch.device("cpu")
        if req == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            logger.warning("CUDA requested for PriceTrajectoryForecaster, but CUDA is unavailable; using CPU.")
            return torch.device("cpu")
        if req == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            logger.warning("MPS requested for PriceTrajectoryForecaster, but MPS is unavailable; using CPU.")
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _effective_batch_size(self) -> int:
        return min(32, max(1, int(self.BATCH_SIZE)))

    def _effective_hidden_size(self) -> int:
        return min(64, max(8, int(self.HIDDEN_SIZE)))

    def _release_device_cache(self) -> None:
        if TORCH_AVAILABLE and self._device is not None and self._device.type == "cuda":
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _build_sequences(
        X: np.ndarray,
        y: np.ndarray,
        seq_len: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Converts (N, F) matrix into overlapping (N-seq_len, seq_len, F) sequences."""
        X_seqs, y_seqs = [], []
        for i in range(seq_len, len(X)):
            X_seqs.append(X[i - seq_len : i])
            y_seqs.append(y[i - 1])
        return np.array(X_seqs, dtype=np.float32), np.array(y_seqs, dtype=np.float32)

    def _calibrate_conformal_on_val(
        self,
        net: Any,
        X_val_t: "torch.Tensor",
        y_val: np.ndarray,
    ) -> float:
        """Runs batched MC-Dropout passes over validation sequences to calibrate interval scale."""
        passes = min(self.MC_PASSES, 10)
        batch_size = self._effective_batch_size()
        n_val = len(X_val_t)
        if n_val == 0:
            return float(self.SIGMA_SCALE)

        preds = []
        net.train()
        with torch.no_grad():
            for _ in range(passes):
                pass_chunks = []
                for start in range(0, n_val, batch_size):
                    xb = X_val_t[start : start + batch_size].to(self._device)
                    pass_chunks.append(net(xb).cpu().numpy())
                preds.append(np.concatenate(pass_chunks, axis=0))
        net.eval()
        self._release_device_cache()
        stacked = np.stack(preds, axis=0)
        mean_val = stacked.mean(axis=0)
        std_val = stacked.std(axis=0)
        return compute_conformal_quantile(
            y_val,
            mean_val,
            std_val,
            alpha=self.CONFORMAL_ALPHA,
            min_scale=self.SIGMA_SCALE,
        )

    def _validate_features(self, df: pd.DataFrame, context: str) -> None:
        """Validates presence and finiteness (no NaN/Inf) of `self.feature_cols`."""
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for {context}: {missing}")
        try:
            values = df[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Non-numeric values detected in feature columns for {context}: {exc}"
            ) from exc
        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite (NaN or Inf) values detected in feature columns for {context}."
            )

    def _train_dl_model(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Trains BiLSTM+Attention chronologically with purged train/val split and conformal calibration."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available.")
        if df is None or df.empty:
            raise ValueError("Cannot train PriceTrajectoryForecaster on an empty DataFrame.")

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        self._validate_features(df, context="_train_dl_model")

        _set_seed(seed)
        self._device = self._get_device()
        logger.info(f"Training DL Forecaster ({self.feature_schema}) on device: {self._device}")

        data, target_cols = self.create_multi_step_targets(df)
        X_raw = data[self.feature_cols].values.astype(np.float32)
        y_raw = data[target_cols].values.astype(np.float32)
        if self.normalize_targets:
            bar_vol = self._estimate_bar_vol(data)[:, np.newaxis].astype(np.float32)
            y_raw = np.clip(y_raw / bar_vol, -10.0, 10.0)
        if not np.isfinite(y_raw).all():
            raise ValueError("Non-finite target returns detected during _train_dl_model.")

        total_rows = len(X_raw)
        if total_rows < self.SEQ_LEN + 10:
            raise ValueError(
                f"Too few rows ({total_rows}) for SEQ_LEN={self.SEQ_LEN}. "
                f"Need ≥ {self.SEQ_LEN + 10}."
            )

        split_row = max(self.SEQ_LEN + 1, int(total_rows * 0.8))
        safe_train_end = (
            split_row - self.forecast_horizon
            if split_row > self.SEQ_LEN + self.forecast_horizon + 2
            else split_row
        )

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_raw[:safe_train_end])
        val_start = max(0, split_row - self.SEQ_LEN + 1)
        X_val_context = self.scaler.transform(X_raw[val_start:])
        y_val_context = y_raw[val_start:]

        X_train, y_train = self._build_sequences(
            X_train_scaled, y_raw[:safe_train_end], self.SEQ_LEN
        )
        X_val, y_val = self._build_sequences(X_val_context, y_val_context, self.SEQ_LEN)

        if len(X_train) < 2 or len(X_val) < 1:
            raise ValueError(
                f"Insufficient train/val sequences (train={len(X_train)}, val={len(X_val)})."
            )

        if len(X_val) >= 10:
            val_mid = len(X_val) // 2
            X_es, y_es = X_val[:val_mid], y_val[:val_mid]
            X_cal, y_cal = X_val[val_mid:], y_val[val_mid:]
        else:
            X_es, y_es = X_val, y_val
            X_cal, y_cal = X_val, y_val

        eff_batch = self._effective_batch_size()
        eff_hidden = self._effective_hidden_size()

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
            batch_size=eff_batch,
            shuffle=True,
        )
        X_es_cpu = torch.from_numpy(X_es)
        y_es_cpu = torch.from_numpy(y_es)
        X_cal_cpu = torch.from_numpy(X_cal)

        self._model_config = {
            "hidden_size": eff_hidden,
            "num_layers": self.NUM_LAYERS,
            "dropout": self.DROPOUT,
        }
        net = _BiLSTMAttentionForecaster(
            n_features=X_train.shape[2],
            hidden_size=self._model_config["hidden_size"],
            num_layers=self._model_config["num_layers"],
            dropout=self._model_config["dropout"],
            forecast_horizon=self.forecast_horizon,
        ).to(self._device)

        optimizer = AdamW(net.parameters(), lr=self.LR, weight_decay=self.WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.MAX_EPOCHS, eta_min=1e-5)
        criterion = nn.HuberLoss(delta=1.0 if self.normalize_targets else 0.02)

        best_val_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        patience_counter = 0

        try:
            for epoch in range(1, self.MAX_EPOCHS + 1):
                net.train()
                for xb, yb in train_loader:
                    xb, yb = xb.to(self._device), yb.to(self._device)
                    optimizer.zero_grad()
                    loss = criterion(net(xb), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    optimizer.step()
                scheduler.step()

                net.eval()
                val_loss_sum = 0.0
                val_count = 0
                with torch.no_grad():
                    for start in range(0, len(X_es_cpu), eff_batch):
                        xb_val = X_es_cpu[start : start + eff_batch].to(self._device)
                        yb_val = y_es_cpu[start : start + eff_batch].to(self._device)
                        batch_loss = float(criterion(net(xb_val), yb_val).item())
                        val_loss_sum += batch_loss * len(xb_val)
                        val_count += len(xb_val)
                val_loss = val_loss_sum / max(1, val_count)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.PATIENCE:
                        break

            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()

            self._conformal_scale = self._calibrate_conformal_on_val(net, X_cal_cpu, y_cal)
            self.model = net
            self._backend = "dl"
            self.metadata = {
                "backend": "dl",
                "feature_schema": self.feature_schema,
                "normalize_targets": self.normalize_targets,
                "device": str(self._device),
                "batch_size": eff_batch,
                "hidden_size": eff_hidden,
                "trained_ticker": ticker or "UNKNOWN",
                "trained_interval": interval,
                "best_val_loss": round(best_val_loss, 6),
                "conformal_scale": self._conformal_scale,
                "n_train_sequences": len(X_train),
                "n_val_sequences": len(X_val),
            }
            logger.info(
                f"DL Training complete | Best Val Loss: {best_val_loss:.6f} | "
                f"Conformal Scale: {self._conformal_scale:.2f}σ"
            )
            return {
                "backend": "dl",
                "best_val_loss": round(best_val_loss, 6),
                "conformal_scale": self._conformal_scale,
            }
        finally:
            self._release_device_cache()

    def _mc_dropout_predict(
        self,
        x_seq: "torch.Tensor",
        n_passes: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs n_passes stochastic forward passes with calibrated uncertainty bands."""
        assert TORCH_AVAILABLE and self.model is not None
        x_seq = x_seq.to(self._device)

        preds = []
        self.model.train()
        with torch.no_grad():
            for _ in range(n_passes):
                preds.append(self.model(x_seq).cpu().numpy())
        self.model.eval()

        stacked = np.stack(preds, axis=0)
        mean_r = stacked.mean(axis=0)[0]
        std_r = stacked.std(axis=0)[0]
        scale = max(self.SIGMA_SCALE, float(self._conformal_scale))
        return mean_r, mean_r + scale * std_r, mean_r - scale * std_r

    def _train_quantile_gb_model(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Trains a native quantile gradient-boosting forecaster (p10 / p50 / p90)
        using HistGradientBoostingRegressor pinball loss for calibrated intervals
        without relying on large neural networks.
        """
        if df is None or df.empty:
            raise ValueError("Cannot train PriceTrajectoryForecaster on an empty DataFrame.")

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        self._validate_features(df, context="_train_quantile_gb_model")
        data, target_cols = self.create_multi_step_targets(df)
        if len(data) < 25:
            raise ValueError(
                f"Too few rows ({len(data)}) after {self.forecast_horizon}-step target creation "
                "for quantile gradient boosting (need >= 25)."
            )

        X = data[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
        y = data[target_cols].to_numpy(dtype=np.float64, copy=False)
        if self.normalize_targets:
            bar_vol = self._estimate_bar_vol(data)[:, np.newaxis]
            y_model = np.clip(y / bar_vol, -10.0, 10.0)
        else:
            y_model = y

        split_idx = max(15, int(len(X) * 0.8))
        safe_train_end = (
            split_idx - self.forecast_horizon
            if split_idx > self.forecast_horizon + 15
            else split_idx
        )
        X_train, y_train = X[:safe_train_end], y_model[:safe_train_end]
        X_val, y_val = X[split_idx:], y_model[split_idx:]
        min_leaf = min(20, max(5, len(X_train) // 12))

        models: Dict[str, List[HistGradientBoostingRegressor]] = {
            "p10": [],
            "p50": [],
            "p90": [],
        }
        quantiles = [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]
        val_preds: Dict[str, List[np.ndarray]] = {"p10": [], "p50": [], "p90": []}

        for step_idx in range(self.forecast_horizon):
            ys = y_train[:, step_idx]
            for key, q in quantiles:
                reg = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.05,
                    min_samples_leaf=min_leaf,
                    l2_regularization=1.0,
                    random_state=42,
                )
                reg.fit(X_train, ys)
                models[key].append(reg)
                if len(X_val) > 0:
                    val_preds[key].append(reg.predict(X_val))

        coverage_pct: Optional[float] = None
        if len(X_val) > 0:
            p10_v = np.stack(val_preds["p10"], axis=1)
            p50_v = np.stack(val_preds["p50"], axis=1)
            p90_v = np.stack(val_preds["p90"], axis=1)
            lo_v = np.minimum(p10_v, p50_v)
            hi_v = np.maximum(p90_v, p50_v)
            coverage_pct = round(float(np.mean((y_val >= lo_v) & (y_val <= hi_v)) * 100.0), 2)

        self.model = models
        self._backend = "quantile_gb"
        self.metadata = {
            "backend": "quantile_gb",
            "feature_schema": self.feature_schema,
            "normalize_targets": self.normalize_targets,
            "trained_ticker": ticker or "UNKNOWN",
            "trained_interval": interval,
            "oos_coverage_pct": coverage_pct,
            "n_train": len(X_train),
            "n_val": len(X_val),
        }
        if save:
            self.save_model()
        return {
            "backend": "quantile_gb",
            "oos_coverage_pct": coverage_pct,
            "normalize_targets": self.normalize_targets,
        }

    def _predict_quantile_gb(
        self, latest_row: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._validate_features(latest_row, context="_predict_quantile_gb")
        X_last = latest_row[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
        lo = np.array([m.predict(X_last)[0] for m in self.model["p10"]], dtype=np.float64)
        mid = np.array([m.predict(X_last)[0] for m in self.model["p50"]], dtype=np.float64)
        hi = np.array([m.predict(X_last)[0] for m in self.model["p90"]], dtype=np.float64)
        lo = np.minimum(lo, mid)
        hi = np.maximum(hi, mid)
        if self.metadata.get("normalize_targets", False):
            scale = float(self._estimate_bar_vol(latest_row)[0])
            lo, mid, hi = lo * scale, mid * scale, hi * scale
        return mid, hi, lo

    def _train_sklearn_fallback(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
        save: bool = True,
    ) -> Dict[str, Any]:
        """Trains the fallback MultiOutputRegressor (RandomForest)."""
        if df is None or df.empty:
            raise ValueError("Cannot train PriceTrajectoryForecaster on an empty DataFrame.")

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        self._validate_features(df, context="_train_sklearn_fallback")

        logger.info("Training sklearn MultiOutputRegressor fallback...")
        data, target_cols = self.create_multi_step_targets(df)
        if len(data) < 2:
            raise ValueError(
                f"Too few rows ({len(data)}) after {self.forecast_horizon}-step target creation "
                "to train PriceTrajectoryForecaster (need at least 2)."
            )

        X = data[self.feature_cols]
        y = data[target_cols]

        split_idx = max(1, int(len(X) * 0.8))
        safe_train_end = (
            split_idx - self.forecast_horizon
            if split_idx > self.forecast_horizon + 2
            else split_idx
        )
        sklearn_model = MultiOutputRegressor(
            RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        )
        sklearn_model.fit(X.iloc[:safe_train_end], y.iloc[:safe_train_end])
        score = (
            float(sklearn_model.score(X.iloc[split_idx:], y.iloc[split_idx:]))
            if split_idx < len(X)
            else float(sklearn_model.score(X, y))
        )

        self.model = sklearn_model
        self._backend = "sklearn"
        self.metadata = {
            "backend": "sklearn",
            "feature_schema": self.feature_schema,
            "trained_ticker": ticker or "UNKNOWN",
            "trained_interval": interval,
            "oos_r2_score": round(score, 4),
        }

        if save:
            self.save_model()
        return {"backend": "sklearn", "r2_score": round(score, 4)}

    def _predict_dl(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.scaler is not None, "Scaler must be fitted before DL inference."
        self._validate_features(df, context="_predict_dl")
        win = min(self.SEQ_LEN, len(df))
        X_scaled = self.scaler.transform(df[self.feature_cols].values[-win:].astype(np.float32))
        if win < self.SEQ_LEN:
            pad = np.zeros((self.SEQ_LEN - win, X_scaled.shape[1]), dtype=np.float32)
            X_scaled = np.vstack([pad, X_scaled])
        mean_r, upper_r, lower_r = self._mc_dropout_predict(
            torch.from_numpy(X_scaled[np.newaxis, :, :]), n_passes=self.MC_PASSES
        )
        if self.metadata.get("normalize_targets", False):
            scale = float(self._estimate_bar_vol(df.iloc[[-1]])[0])
            return mean_r * scale, upper_r * scale, lower_r * scale
        return mean_r, upper_r, lower_r

    def _predict_sklearn(self, latest_row: pd.DataFrame) -> np.ndarray:
        self._validate_features(latest_row, context="_predict_sklearn")
        return self.model.predict(latest_row[self.feature_cols])[0]

    def create_multi_step_targets(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Creates N-step ahead cumulative relative return targets while preserving index."""
        data = df.copy()
        target_cols = []
        for step in range(1, self.forecast_horizon + 1):
            col_name = f"Target_Step_{step}"
            data[col_name] = (
                data["Adj Close"].shift(-step) - data["Adj Close"]
            ) / data["Adj Close"]
            target_cols.append(col_name)
        return data.dropna(subset=target_cols), target_cols

    def train(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        interval: str = "1d",
        save: bool = True,
    ) -> Dict[str, Any]:
        """Trains the configured backend (auto: BiLSTM -> quantile_gb -> sklearn RF, with short-IPO fallback)."""
        if df is None or df.empty:
            raise ValueError("Cannot train PriceTrajectoryForecaster on an empty DataFrame.")

        if self.preferred_backend == "quantile_gb":
            try:
                return self._train_quantile_gb_model(df, ticker=ticker, interval=interval, save=save)
            except ValueError:
                return self._train_sklearn_fallback(df, ticker=ticker, interval=interval, save=save)
        if self.preferred_backend == "sklearn":
            return self._train_sklearn_fallback(df, ticker=ticker, interval=interval, save=save)

        # Short-IPO safety: when below BiLSTM SEQ_LEN + 10, route directly to quantile_gb or sklearn
        if len(df) < self.SEQ_LEN + 10 + self.forecast_horizon:
            target_rows = max(0, len(df) - self.forecast_horizon)
            if target_rows < self.SEQ_LEN + 10:
                if target_rows >= 25:
                    logger.info(
                        f"Short listing length ({len(df)} rows, {target_rows} target rows < {self.SEQ_LEN + 10}); "
                        "routing forecaster directly to quantile_gb."
                    )
                    return self._train_quantile_gb_model(df, ticker=ticker, interval=interval, save=save)
                logger.info(
                    f"Short listing length ({len(df)} rows, {target_rows} target rows < 25); "
                    "routing forecaster directly to sklearn fallback."
                )
                return self._train_sklearn_fallback(df, ticker=ticker, interval=interval, save=save)

        if TORCH_AVAILABLE:
            try:
                metrics = self._train_dl_model(df, ticker=ticker, interval=interval)
                if save:
                    self.save_model()
                return metrics
            except Exception as exc:
                logger.warning(f"DL training failed: {exc} -> switching to quantile_gb fallback.")
        try:
            return self._train_quantile_gb_model(df, ticker=ticker, interval=interval, save=save)
        except Exception as exc:
            logger.warning(f"quantile_gb training failed: {exc} -> switching to sklearn RF fallback.")
        return self._train_sklearn_fallback(df, ticker=ticker, interval=interval, save=save)

    def evaluate_on_df(self, test_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluates the currently loaded/trained forecaster checkpoint on ``test_df``
        without retraining, returning horizon-end RMSE, MAE, and directional accuracy (%).
        """
        if self.model is None or self._backend == "none":
            raise RuntimeError("PriceTrajectoryForecaster is not trained or loaded.")
        if test_df is None or test_df.empty:
            return {"n_samples": 0, "rmse": None, "mae": None, "directional_accuracy_pct": None}

        work = test_df.sort_index() if not test_df.index.is_monotonic_increasing else test_df
        self._validate_features(work, context="PriceTrajectoryForecaster.evaluate_on_df")
        data, target_cols = self.create_multi_step_targets(work)
        if data.empty:
            return {"n_samples": 0, "rmse": None, "mae": None, "directional_accuracy_pct": None}

        y_true = data[target_cols].to_numpy(dtype=np.float64, copy=False)
        normalize = bool(self.metadata.get("normalize_targets", self.normalize_targets))

        if self._backend == "dl" and TORCH_AVAILABLE:
            assert self.scaler is not None, "Scaler must be present for DL evaluation."
            X_scaled = self.scaler.transform(data[self.feature_cols].to_numpy(dtype=np.float32))
            if len(X_scaled) > self.SEQ_LEN:
                X_seq, y_eval = self._build_sequences(X_scaled, y_true.astype(np.float32), self.SEQ_LEN)
                eval_rows = data.iloc[self.SEQ_LEN - 1 : len(data) - 1]
            else:
                pad_x = np.zeros((self.SEQ_LEN - 1, X_scaled.shape[1]), dtype=np.float32)
                padded_x = np.vstack([pad_x, X_scaled])
                X_seq = np.array(
                    [padded_x[k : k + self.SEQ_LEN] for k in range(len(X_scaled))],
                    dtype=np.float32,
                )
                y_eval = y_true.astype(np.float32)
                eval_rows = data

            if len(X_seq) == 0:
                return {"n_samples": 0, "rmse": None, "mae": None, "directional_accuracy_pct": None}

            eff_batch = self._effective_batch_size()
            if self._device is None:
                self._device = self._get_device()
            self.model = self.model.to(self._device)
            self.model.eval()
            preds_list = []
            with torch.no_grad():
                for start in range(0, len(X_seq), eff_batch):
                    xb = torch.from_numpy(X_seq[start : start + eff_batch]).to(self._device)
                    preds_list.append(self.model(xb).cpu().numpy())
            self._release_device_cache()
            y_pred = np.concatenate(preds_list, axis=0).astype(np.float64)
            y_true_eval = y_eval.astype(np.float64)
            if normalize:
                vol_scale = self._estimate_bar_vol(eval_rows)[: len(y_pred), np.newaxis]
                y_pred = y_pred * vol_scale
        elif self._backend == "quantile_gb":
            X_mat = data[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
            y_pred = np.stack([m.predict(X_mat) for m in self.model["p50"]], axis=1)
            if normalize:
                y_pred = y_pred * self._estimate_bar_vol(data)[:, np.newaxis]
            y_true_eval = y_true
        else:
            y_pred = np.asarray(self.model.predict(data[self.feature_cols]), dtype=np.float64)
            y_true_eval = y_true

        err = y_pred - y_true_eval
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))

        end_pred = y_pred[:, -1]
        end_true = y_true_eval[:, -1]
        non_zero = np.abs(end_true) > 1e-9
        if np.any(non_zero):
            da = float(np.mean(np.sign(end_pred[non_zero]) == np.sign(end_true[non_zero])) * 100.0)
        else:
            da = 100.0

        return {
            "n_samples": int(len(y_true_eval)),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "directional_accuracy_pct": round(da, 2),
        }

    def save_model(self) -> None:
        """Persists DL state dict (or sklearn fallback) and SHA-256 sidecar to disk."""
        if (
            self._backend == "dl"
            and TORCH_AVAILABLE
            and self.model is not None
            and self.scaler is not None
        ):
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            scaler_stats = {
                "mean": self.scaler.mean_.tolist(),
                "scale": self.scaler.scale_.tolist(),
                "var": self.scaler.var_.tolist(),
                "n_samples_seen": int(np.sum(self.scaler.n_samples_seen_)),
            }
            payload = {
                "backend": "dl",
                "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                "scaler_stats": scaler_stats,
                "features": self.feature_cols,
                "horizon": self.forecast_horizon,
                "n_features": len(self.feature_cols),
                "model_config": self._model_config,
                "metadata": self.metadata,
            }
            torch.save(payload, self.model_path)
            _write_sha256_sidecar(self.model_path)
            logger.info(f"DL forecaster saved -> {self.model_path}")
        elif self._backend in ("sklearn", "quantile_gb") and self.model is not None:
            self.sklearn_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.sklearn_path, "wb") as f:
                pickle.dump(
                    {
                        "backend": self._backend,
                        "model": self.model,
                        "features": self.feature_cols,
                        "horizon": self.forecast_horizon,
                        "metadata": self.metadata,
                    },
                    f,
                )
            _write_sha256_sidecar(self.sklearn_path)
            logger.info(f"{self._backend} forecaster saved -> {self.sklearn_path}")

    def load_model(self) -> bool:
        """Loads DL checkpoint (`weights_only=True` first, legacy fallback) or sklearn pickle."""
        if self.model_path.exists() and TORCH_AVAILABLE:
            if not _verify_sha256_sidecar(self.model_path):
                return False
            try:
                try:
                    payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
                except Exception as weights_only_exc:
                    logger.warning(
                        f"Checkpoint {self.model_path.name} could not load with weights_only=True "
                        f"({weights_only_exc}). Falling back to deprecated weights_only=False for "
                        "legacy checkpoint compatibility — re-train to upgrade."
                    )
                    payload = torch.load(self.model_path, map_location="cpu", weights_only=False)

                if payload.get("backend") == "dl":
                    cfg = payload["model_config"]
                    net = _BiLSTMAttentionForecaster(
                        n_features=payload["n_features"],
                        hidden_size=cfg["hidden_size"],
                        num_layers=cfg["num_layers"],
                        dropout=cfg["dropout"],
                        forecast_horizon=payload["horizon"],
                    )
                    net.load_state_dict(payload["state_dict"])
                    net.eval()

                    scaler = (
                        _build_scaler_from_stats(payload["scaler_stats"])
                        if "scaler_stats" in payload
                        else payload["scaler"]
                    )
                    requested_schema = self.feature_schema
                    loaded_metadata = dict(payload.get("metadata", {}))
                    loaded_schema = loaded_metadata.get("feature_schema", FEATURE_SCHEMA_V1)
                    if loaded_schema != requested_schema:
                        logger.warning(
                            f"PriceTrajectoryForecaster checkpoint schema '{loaded_schema}' "
                            f"differs from requested '{requested_schema}'; adopting checkpoint "
                            f"schema '{loaded_schema}'."
                        )

                    self._device = self._get_device()
                    self.model = net.to(self._device)
                    self.scaler = scaler
                    self.feature_cols = list(payload["features"])
                    self.forecast_horizon = int(payload["horizon"])
                    self._model_config = dict(cfg)
                    self.metadata = loaded_metadata
                    self.feature_schema = loaded_schema
                    self._conformal_scale = float(
                        self.metadata.get("conformal_scale", self.SIGMA_SCALE)
                    )
                    self._backend = "dl"
                    logger.info("DL forecaster (BiLSTM+Attention) loaded successfully.")
                    return True
            except Exception as exc:
                logger.warning(f"DL model load failed ({exc}). Trying sklearn fallback...")

        pkl_candidates: List[Path] = []
        for cand in (self.sklearn_path, self.model_path.with_suffix(".pkl")):
            if cand not in pkl_candidates:
                pkl_candidates.append(cand)

        for pkl_path in pkl_candidates:
            if not pkl_path.exists():
                continue
            if not _verify_sha256_sidecar(pkl_path):
                return False
            try:
                with open(pkl_path, "rb") as f:
                    data = pickle.load(f)
                requested_schema = self.feature_schema
                loaded_metadata = dict(data.get("metadata", {}))
                loaded_schema = loaded_metadata.get("feature_schema", FEATURE_SCHEMA_V1)
                if loaded_schema != requested_schema:
                    logger.warning(
                        f"PriceTrajectoryForecaster (sklearn) checkpoint schema '{loaded_schema}' "
                        f"differs from requested '{requested_schema}'; adopting checkpoint "
                        f"schema '{loaded_schema}'."
                    )

                self.model = data["model"]
                self.feature_cols = list(data["features"])
                self.forecast_horizon = int(data["horizon"])
                self.metadata = loaded_metadata
                self.feature_schema = loaded_schema
                self._backend = str(data.get("backend", loaded_metadata.get("backend", "sklearn")))
                self.normalize_targets = bool(loaded_metadata.get("normalize_targets", False))
                logger.info(f"{self._backend} forecaster loaded from disk ({pkl_path.name}).")
                return True
            except Exception as exc:
                logger.error(f"sklearn fallback load failed ({pkl_path}): {exc}")
                return False

        logger.warning("No trained forecaster found on disk.")
        return False

    @staticmethod
    def _infer_time_delta(index_values: pd.DatetimeIndex, interval: str = "1d") -> pd.Timedelta:
        if len(index_values) >= 2:
            diffs = pd.Series(index_values).diff().dropna()
            positive = diffs[diffs > pd.Timedelta(0)]
            if not positive.empty:
                return positive.median()
        return _INTERVAL_TO_TIMEDELTA.get(interval, pd.Timedelta(days=1))

    def forecast_trajectory(
        self,
        df: pd.DataFrame,
        history_window: int = 60,
        interval: str = "1d",
        ticker: str = "",
        business_days: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Projects future price trajectory anchored to the last observed price and timestamp."""
        if df is None or df.empty:
            raise ValueError("Cannot forecast trajectory on an empty DataFrame.")

        if self.model is None and not self.load_model():
            logger.warning("No forecaster loaded — training in-memory on provided data...")
            self.train(df, ticker=ticker, interval=interval, save=False)

        latest_row = df.iloc[[-1]]
        last_observed_price = float(latest_row["Adj Close"].values[0])
        decimals = 4 if last_observed_price < 10.0 else 2

        if self._backend == "dl" and TORCH_AVAILABLE:
            mean_returns, upper_returns, lower_returns = self._predict_dl(df)
        elif self._backend == "quantile_gb":
            mean_returns, upper_returns, lower_returns = self._predict_quantile_gb(latest_row)
        else:
            mean_returns = self._predict_sklearn(latest_row)
            raw_bb = (
                float(latest_row["BB_width"].values[0])
                if "BB_width" in latest_row.columns
                else float("nan")
            )
            recent_bb_width = raw_bb / 100.0 if np.isfinite(raw_bb) and raw_bb >= 0 else 0.0
            volatility_scale = max(0.015, recent_bb_width * 0.5)
            upper_returns = np.array(
                [r + volatility_scale * np.sqrt(i + 1) for i, r in enumerate(mean_returns)]
            )
            lower_returns = np.array(
                [r - volatility_scale * np.sqrt(i + 1) for i, r in enumerate(mean_returns)]
            )

        forecast_prices = [round(last_observed_price * (1.0 + float(r)), decimals) for r in mean_returns]
        upper_bounds = [round(last_observed_price * (1.0 + float(r)), decimals) for r in upper_returns]
        lower_bounds = [round(last_observed_price * (1.0 + float(r)), decimals) for r in lower_returns]

        dt_index: Optional[pd.DatetimeIndex] = None
        if isinstance(df.index, pd.DatetimeIndex):
            dt_index = df.index
            time_delta = self._infer_time_delta(dt_index, interval=interval)
            last_timestamp = dt_index[-1]
            hist_slice = df.tail(history_window)
            historical_dates = [d.strftime("%Y-%m-%d %H:%M") for d in hist_slice.index]
        elif "Date" in df.columns:
            date_col = pd.DatetimeIndex(pd.to_datetime(df["Date"]))
            dt_index = date_col
            time_delta = self._infer_time_delta(date_col, interval=interval)
            last_timestamp = date_col[-1]
            hist_slice = df.tail(history_window)
            historical_dates = [
                d.strftime("%Y-%m-%d %H:%M") for d in pd.to_datetime(hist_slice["Date"])
            ]
        else:
            logger.warning("No DatetimeIndex or Date column found — synthesizing timestamps.")
            last_timestamp = pd.Timestamp.now()
            time_delta = _INTERVAL_TO_TIMEDELTA.get(interval, pd.Timedelta(days=1))
            hist_len = min(history_window, len(df))
            historical_dates = [
                (last_timestamp - (time_delta * (hist_len - 1 - i))).strftime("%Y-%m-%d %H:%M")
                for i in range(hist_len)
            ]

        clean_interval = str(interval).strip().lower()
        if clean_interval == "1d":
            if business_days is not None:
                use_bday = bool(business_days)
            elif dt_index is not None:
                has_weekend_bars = bool((dt_index.dayofweek >= 5).any())
                use_bday = (not has_weekend_bars) and (not is_crypto_ticker(ticker))
            else:
                use_bday = False
        else:
            use_bday = False

        if use_bday:
            forecast_dates = [
                (last_timestamp + pd.offsets.BDay(step)).strftime("%Y-%m-%d %H:%M")
                for step in range(1, self.forecast_horizon + 1)
            ]
        else:
            forecast_dates = [
                (last_timestamp + (time_delta * step)).strftime("%Y-%m-%d %H:%M")
                for step in range(1, self.forecast_horizon + 1)
            ]

        return {
            "last_observed_price": round(last_observed_price, decimals),
            "historical_dates": historical_dates,
            "historical_prices": [
                round(float(p), decimals) for p in df.tail(history_window)["Adj Close"]
            ],
            "forecast_dates": forecast_dates,
            "forecast_prices": forecast_prices,
            "upper_bounds": upper_bounds,
            "lower_bounds": lower_bounds,
            "horizon_steps": self.forecast_horizon,
            "uncertainty_scale": round(max(self.SIGMA_SCALE, float(self._conformal_scale)), 4),
        }
