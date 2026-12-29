"""
Reinforcement Learning (RL) Trading Environment & Offline DQN Agent.

Provides a Gymnasium-compatible single-asset trading environment with realistic
per-side transaction fees and a PyTorch Deep Q-Network (DQN) agent trained
strictly chronologically with train-only feature scaling. Outputs 5-class
compatible signals (0=SELL/FLAT, 2=HOLD, 4=BUY/LONG) so it benchmarks
apples-to-apples against ``SignalClassifier`` via ``StrategyBacktester``.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

from src.backtester.metrics import StrategyBacktester
from src.config import (
    FEATURE_SCHEMA_VERSION,
    INITIAL_CAPITAL,
    MODELS_DIR,
    TRANSACTION_FEE,
    get_feature_cols,
)
from src.models._integrity import verify_sha256_sidecar, write_sha256_sidecar

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYMNASIUM = True
except ImportError:  # pragma: no cover - optional dependency fallback
    _HAS_GYMNASIUM = False

    class _BaseEnv:
        metadata: Dict[str, Any] = {}

        def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
            return None, {}

    class _FallbackDiscrete:
        def __init__(self, n: int):
            self.n = int(n)

        def sample(self) -> int:
            return random.randrange(self.n)

    class _FallbackBox:
        def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype=np.float32):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class gym:  # type: ignore[no-redef]
        Env = _BaseEnv

    class spaces:  # type: ignore[no-redef]
        Discrete = _FallbackDiscrete
        Box = _FallbackBox


logger = logging.getLogger("RLTradingAgent")

# Action semantics: 0 -> Exit/Flat (maps to signal 0), 1 -> Hold (signal 2), 2 -> Enter/Long (signal 4)
ACTION_TO_SIGNAL = {0: 0, 1: 2, 2: 4}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TradingEnvironment(gym.Env):
    """
    Gymnasium-compatible long/flat OHLCV trading environment.

    Observation vector at step ``t``:
        ``[scaled_features[t]..., position (0 or 1), clipped_unrealized_return]``
    No future prices are exposed in observations. Reward at step ``t`` is the
    step net log-return (after transaction fees on position flips) with a mild
    risk penalty for holding through drawdowns.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        prices: np.ndarray,
        initial_capital: float = INITIAL_CAPITAL,
        transaction_fee: float = TRANSACTION_FEE,
        drawdown_penalty: float = 0.05,
    ) -> None:
        super().__init__()
        if features.ndim != 2:
            raise ValueError("features must be a 2D array of shape (T, F).")
        if len(features) != len(prices):
            raise ValueError("features and prices must have the same length.")
        if len(features) < 2:
            raise ValueError("TradingEnvironment requires at least 2 bars.")
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(prices)):
            raise ValueError("features and prices must contain only finite values.")
        if np.any(prices <= 0):
            raise ValueError("prices must be strictly positive.")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be strictly positive.")
        if transaction_fee < 0:
            raise ValueError("transaction_fee cannot be negative.")

        self.features = features.astype(np.float32)
        self.prices = prices.astype(np.float64)
        self.initial_capital = float(initial_capital)
        self.transaction_fee = float(transaction_fee)
        self.drawdown_penalty = float(drawdown_penalty)

        self.n_steps = len(self.features)
        self.obs_dim = int(self.features.shape[1]) + 2
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self._t = 0
        self._position = 0
        self._entry_price = 0.0
        self._equity = self.initial_capital
        self._peak_equity = self.initial_capital

    def _get_obs(self) -> np.ndarray:
        unrealized = 0.0
        if self._position == 1 and self._entry_price > 0:
            unrealized = float(
                np.clip((self.prices[self._t] - self._entry_price) / self._entry_price, -1.0, 1.0)
            )
        state_tail = np.array([float(self._position), unrealized], dtype=np.float32)
        return np.concatenate([self.features[self._t], state_tail], axis=0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            _set_seed(seed)
        self._t = 0
        self._position = 0
        self._entry_price = 0.0
        self._equity = self.initial_capital
        self._peak_equity = self.initial_capital
        return self._get_obs(), {"equity": self._equity, "position": self._position}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action_int = int(action)
        if action_int not in (0, 1, 2):
            raise ValueError(f"Invalid action {action_int}; expected 0, 1, or 2.")

        prev_equity = self._equity
        fee_paid = 0.0

        # Apply trade transition at current close t before stepping to t+1
        if action_int == 2 and self._position == 0:
            fee_paid = self._equity * self.transaction_fee
            self._equity -= fee_paid
            self._position = 1
            self._entry_price = self.prices[self._t]
        elif action_int == 0 and self._position == 1:
            fee_paid = self._equity * self.transaction_fee
            self._equity -= fee_paid
            self._position = 0
            self._entry_price = 0.0

        p_curr = self.prices[self._t]
        self._t += 1
        p_next = self.prices[self._t]

        if self._position == 1:
            self._equity *= p_next / p_curr

        step_return = (self._equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
        self._peak_equity = max(self._peak_equity, self._equity)
        drawdown = (
            (self._peak_equity - self._equity) / self._peak_equity
            if self._peak_equity > 0
            else 0.0
        )

        # Reward scaled by 100 for stable Q-value gradients
        reward = float((step_return - self.drawdown_penalty * drawdown) * 100.0)
        terminated = self._t >= self.n_steps - 1
        truncated = False
        info = {
            "equity": float(self._equity),
            "position": self._position,
            "step_return": float(step_return),
            "drawdown": float(drawdown),
            "fee_paid": float(fee_paid),
        }
        return self._get_obs(), reward, terminated, truncated, info


class _QNetwork(nn.Module):
    """Lightweight MLP Q-network suitable for CPU/GPU offline training."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64, n_actions: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNTradingAgent:
    """
    Offline Deep Q-Network trading policy agent with:
      - Chronological train-only ``StandardScaler`` (zero leakage)
      - Experience replay & target network
      - Safe ``weights_only=True`` checkpointing + ``.sha256`` sidecar integrity
      - Side-by-side ``WalkForwardValidator``/``StrategyBacktester`` comparison helper
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        feature_schema: str = FEATURE_SCHEMA_VERSION,
        hidden_dim: int = 64,
        gamma: float = 0.98,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        norm_device = str(device or "auto").strip().lower()
        if norm_device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError(
                f"Unsupported device '{device}'. Expected 'auto', 'cpu', 'cuda', or 'mps'."
            )
        self.model_path = Path(model_path) if model_path is not None else MODELS_DIR / "rl_dqn_agent.pth"
        self.feature_schema = feature_schema
        self.feature_cols: List[str] = get_feature_cols(feature_schema)
        self.hidden_dim = min(64, max(8, int(hidden_dim)))
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.seed = int(seed)
        self.requested_device = norm_device
        self.device = self._resolve_device(norm_device)

        self.scaler: Optional[StandardScaler] = None
        self.q_net: Optional[_QNetwork] = None
        self.metadata: Dict[str, Any] = {}

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        req = str(requested or "auto").strip().lower()
        if req == "cpu":
            return torch.device("cpu")
        if req == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            logger.warning("CUDA requested for DQNTradingAgent, but CUDA is unavailable; using CPU.")
            return torch.device("cpu")
        if req == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _release_device_cache(self) -> None:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prepare_matrix(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty.")
        work = df.sort_index() if not df.index.is_monotonic_increasing else df
        missing = [c for c in self.feature_cols if c not in work.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for RL agent: {missing}")
        if "Adj Close" not in work.columns:
            raise ValueError("Input DataFrame must contain 'Adj Close'.")

        X = work[self.feature_cols].to_numpy(dtype=np.float64)
        prices = work["Adj Close"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(prices)):
            raise ValueError("RL agent input contains NaN or infinite values.")
        return X, prices

    def train(
        self,
        df: pd.DataFrame,
        episodes: int = 12,
        batch_size: int = 32,
        buffer_capacity: int = 4096,
        train_ratio: float = 0.8,
        ticker: str = "UNKNOWN",
        interval: str = "1d",
        save: bool = True,
    ) -> Dict[str, Any]:
        """Trains the DQN agent strictly on the chronological training slice."""
        if episodes < 1:
            raise ValueError("episodes must be >= 1.")
        if not (0.5 <= train_ratio <= 1.0):
            raise ValueError("train_ratio must be in [0.5, 1.0].")

        _set_seed(self.seed)
        effective_batch_size = min(32, max(1, int(batch_size)))
        X_raw, prices = self._prepare_matrix(df)
        split_idx = int(len(X_raw) * train_ratio)
        if split_idx < 20:
            raise ValueError(
                f"Insufficient training bars for RL agent (got {split_idx}, need >= 20)."
            )

        X_train_raw, prices_train = X_raw[:split_idx], prices[:split_idx]
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train_raw)

        env = TradingEnvironment(X_train, prices_train)
        self.q_net = _QNetwork(env.obs_dim, hidden_dim=self.hidden_dim, n_actions=3).to(self.device)
        target_net = _QNetwork(env.obs_dim, hidden_dim=self.hidden_dim, n_actions=3).to(self.device)
        target_net.load_state_dict(self.q_net.state_dict())
        optimizer = optim.Adam(self.q_net.parameters(), lr=self.lr)
        criterion = nn.SmoothL1Loss()

        replay: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=buffer_capacity
        )
        eps_start, eps_end = 1.0, 0.05
        episode_equities: List[float] = []
        step_count = 0

        try:
            for ep in range(episodes):
                epsilon = eps_end + (eps_start - eps_end) * max(0.0, 1.0 - ep / max(episodes - 1, 1))
                obs, _ = env.reset(seed=self.seed + ep)
                done = False
                while not done:
                    if random.random() < epsilon:
                        action = int(env.action_space.sample())
                    else:
                        with torch.no_grad():
                            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                            action = int(torch.argmax(self.q_net(obs_t), dim=1).item())

                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    replay.append((obs, action, reward, next_obs, done))
                    obs = next_obs
                    step_count += 1

                    if len(replay) >= effective_batch_size:
                        batch = random.sample(replay, effective_batch_size)
                        b_obs = torch.tensor(np.array([x[0] for x in batch]), dtype=torch.float32, device=self.device)
                        b_act = torch.tensor([x[1] for x in batch], dtype=torch.long, device=self.device).unsqueeze(1)
                        b_rew = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
                        b_nxt = torch.tensor(np.array([x[3] for x in batch]), dtype=torch.float32, device=self.device)
                        b_don = torch.tensor([float(x[4]) for x in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

                        q_vals = self.q_net(b_obs).gather(1, b_act)
                        with torch.no_grad():
                            max_next_q = target_net(b_nxt).max(dim=1, keepdim=True).values
                            target_q = b_rew + self.gamma * (1.0 - b_don) * max_next_q

                        loss = criterion(q_vals, target_q)
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
                        optimizer.step()

                    if step_count % 64 == 0:
                        target_net.load_state_dict(self.q_net.state_dict())

                episode_equities.append(round(float(info["equity"]), 2))
        finally:
            self._release_device_cache()

        oos_metrics: Dict[str, Any] = {}
        if len(X_raw) - split_idx >= 10:
            oos_df = (df.sort_index() if not df.index.is_monotonic_increasing else df).iloc[split_idx:].copy()
            oos_df["RL_Signal"] = self.predict_series(oos_df)
            oos_metrics = StrategyBacktester().run_backtest(
                oos_df, signal_column="RL_Signal", interval=interval, ticker=ticker
            )

        self.metadata = {
            "model_type": "DQNTradingAgent",
            "feature_schema": self.feature_schema,
            "device": str(self.device),
            "batch_size": effective_batch_size,
            "hidden_dim": self.hidden_dim,
            "trained_ticker": ticker,
            "trained_interval": interval,
            "episodes": int(episodes),
            "train_rows": int(split_idx),
            "final_train_equity": episode_equities[-1],
            "gymnasium_backend": _HAS_GYMNASIUM,
            "oos_backtest": oos_metrics,
        }
        if save:
            self.save_model()
        return dict(self.metadata)

    def evaluate_on_df(
        self,
        test_df: pd.DataFrame,
        interval: str = "1d",
        ticker: str = "",
        slippage: float = 0.0005,
        execution: str = "next_open",
    ) -> Dict[str, Any]:
        """Evaluates the already-loaded DQN policy on ``test_df`` without retraining."""
        if self.q_net is None or self.scaler is None:
            raise RuntimeError("DQNTradingAgent is not trained or loaded.")
        if test_df is None or len(test_df) < 2:
            return {"n_eval": 0, "sharpe_ratio": 0.0}
        work = test_df.sort_index() if not test_df.index.is_monotonic_increasing else test_df.copy()
        work["RL_Signal"] = self.predict_series(work)
        kpis = StrategyBacktester(slippage=slippage, execution=execution).run_backtest(
            work, signal_column="RL_Signal", interval=interval, ticker=ticker
        )
        kpis["n_eval"] = int(len(work))
        return kpis

    def predict_series(self, df: pd.DataFrame) -> pd.Series:
        """Rolls the greedy DQN policy sequentially across ``df`` and returns 5-class signals."""
        if self.q_net is None or self.scaler is None:
            raise RuntimeError("DQNTradingAgent is not trained or loaded.")

        work = df.sort_index() if not df.index.is_monotonic_increasing else df
        X_raw, prices = self._prepare_matrix(work)
        X_scaled = self.scaler.transform(X_raw).astype(np.float32)

        signals: List[int] = []
        position = 0
        entry_price = 0.0
        self.q_net.eval()

        with torch.no_grad():
            for t in range(len(X_scaled)):
                unrealized = 0.0
                if position == 1 and entry_price > 0:
                    unrealized = float(np.clip((prices[t] - entry_price) / entry_price, -1.0, 1.0))
                obs = np.concatenate(
                    [X_scaled[t], np.array([float(position), unrealized], dtype=np.float32)]
                )
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                action = int(torch.argmax(self.q_net(obs_t), dim=1).item())
                signals.append(ACTION_TO_SIGNAL[action])

                if action == 2 and position == 0:
                    position = 1
                    entry_price = prices[t]
                elif action == 0 and position == 1:
                    position = 0
                    entry_price = 0.0

        return pd.Series(signals, index=work.index, dtype=int, name="RL_Signal")

    def save_model(self) -> None:
        if self.q_net is None or self.scaler is None:
            raise RuntimeError("Cannot save an untrained DQNTradingAgent.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.q_net.state_dict(),
            "obs_dim": int(len(self.feature_cols) + 2),
            "hidden_dim": self.hidden_dim,
            "feature_schema": self.feature_schema,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "metadata": self.metadata,
        }
        torch.save(payload, self.model_path)
        write_sha256_sidecar(self.model_path)
        logger.info(f"Saved RL DQN checkpoint to {self.model_path}")

    def load_model(self) -> bool:
        if not self.model_path.exists():
            return False
        if not verify_sha256_sidecar(self.model_path):
            logger.error(f"Refusing to load tampered RL checkpoint: {self.model_path}")
            return False
        try:
            payload = torch.load(self.model_path, map_location=self.device, weights_only=True)
            schema = payload.get("feature_schema", self.feature_schema)
            self.feature_schema = schema
            self.feature_cols = get_feature_cols(schema)
            obs_dim = int(payload["obs_dim"])
            self.hidden_dim = int(payload["hidden_dim"])
            self.q_net = _QNetwork(obs_dim, hidden_dim=self.hidden_dim, n_actions=3).to(self.device)
            self.q_net.load_state_dict(payload["state_dict"])
            self.q_net.eval()

            scaler = StandardScaler()
            scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
            scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = len(self.feature_cols)
            self.scaler = scaler
            self.metadata = dict(payload.get("metadata", {}))
            return True
        except Exception as exc:
            logger.error(f"Failed to load RL checkpoint {self.model_path}: {exc}")
            return False


def benchmark_rl_vs_classifier(
    processed_df: pd.DataFrame,
    classifier: Any,
    rl_agent: DQNTradingAgent,
    ticker: str = "UNKNOWN",
    interval: str = "1d",
    train_ratio: float = 0.8,
) -> Dict[str, Any]:
    """
    Runs a side-by-side out-of-sample comparison of ``DQNTradingAgent`` vs
    ``SignalClassifier`` on the exact same chronological holdout slice.
    """
    work = processed_df.sort_index() if not processed_df.index.is_monotonic_increasing else processed_df
    split_idx = int(len(work) * train_ratio)
    oos_df = work.iloc[split_idx:].copy()
    if len(oos_df) < 10:
        raise ValueError("Need at least 10 out-of-sample bars for RL vs Classifier benchmark.")

    oos_df["RL_Signal"] = rl_agent.predict_series(oos_df)
    oos_df["CLF_Signal"] = classifier.predict_series(oos_df)
    bt = StrategyBacktester()
    rl_kpis = bt.run_backtest(oos_df, signal_column="RL_Signal", interval=interval, ticker=ticker)
    clf_kpis = bt.run_backtest(oos_df, signal_column="CLF_Signal", interval=interval, ticker=ticker)

    return {
        "oos_bars": len(oos_df),
        "rl_agent": rl_kpis,
        "signal_classifier": clf_kpis,
    }
