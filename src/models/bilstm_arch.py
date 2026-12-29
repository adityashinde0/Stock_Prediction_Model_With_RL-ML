"""
PyTorch Bidirectional LSTM + Temporal Self-Attention Architecture.
Separated from training/IO orchestration in src/models/forecaster.py.
"""

from src.config import FEATURE_COLS

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


if TORCH_AVAILABLE:

    class _BiLSTMAttentionForecaster(nn.Module):
        """
        Bidirectional LSTM with a lightweight Temporal Self-Attention layer.

        Architecture (forward pass):
            Input    : (batch, seq_len, n_features)
            BiLSTM   : hidden_size=128, num_layers=2, dropout=0.3 -> (batch, seq_len, 256)
            Attention: Linear(256->1) + softmax over time dimension -> (batch, 256)
            Head     : Linear(256->128) -> ReLU -> Dropout(0.3) -> Linear(128->horizon)
            Output   : (batch, horizon) — cumulative relative returns
        """

        def __init__(
            self,
            n_features: int = len(FEATURE_COLS),
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.3,
            forecast_horizon: int = 14,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            lstm_out_size = hidden_size * 2

            self.attention = nn.Linear(lstm_out_size, 1)
            self.dropout = nn.Dropout(dropout)
            head_hidden = max(32, hidden_size)
            self.fc1 = nn.Linear(lstm_out_size, head_hidden)
            self.fc2 = nn.Linear(head_hidden, forecast_horizon)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            lstm_out, _ = self.lstm(x)
            attn_scores = self.attention(lstm_out)
            attn_weights = F.softmax(attn_scores, dim=1)
            context = (lstm_out * attn_weights).sum(dim=1)
            out = F.relu(self.fc1(context))
            out = self.dropout(out)
            return self.fc2(out)

else:

    class _BiLSTMAttentionForecaster:  # type: ignore[no-redef]
        """Placeholder when PyTorch is unavailable."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is not installed.")
