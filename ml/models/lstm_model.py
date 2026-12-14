import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class TemporalAttention(nn.Module):
        """Temporal Self-Attention mechanism weighting critical deceleration frames"""
        def __init__(self, hidden_dim: int):
            super().__init__()
            self.attention_weights = nn.Linear(hidden_dim, 1, bias=False)

        def forward(self, lstm_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # lstm_outputs: (B, seq_len, hidden_dim)
            scores = self.attention_weights(lstm_outputs) # (B, seq_len, 1)
            weights = F.softmax(scores, dim=1) # (B, seq_len, 1)
            context = torch.sum(lstm_outputs * weights, dim=1) # (B, hidden_dim)
            return context, weights.squeeze(-1)

    class BiLSTMWithAttention(nn.Module):
        """
        SafeSight Bidirectional LSTM with Temporal Attention and Multi-Task Heads.
        Input: (B, seq_len=30, input_dim=18)
        Outputs: (p_500ms, p_1000ms, p_1500ms, pred_ttc, attention_weights)
        """
        def __init__(self, input_dim: int = 18, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.3):
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim

            # Feature projection & LayerNorm
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            self.layer_norm = nn.LayerNorm(hidden_dim)

            # Bidirectional LSTM
            self.lstm = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0
            )

            # Temporal Attention
            self.attention = TemporalAttention(hidden_dim * 2)

            # Shared Representation Layer
            self.fc_shared = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # Multi-Task Prediction Heads
            self.head_500ms = nn.Linear(hidden_dim, 1)   # Risk at 0.5s
            self.head_1000ms = nn.Linear(hidden_dim, 1)  # Risk at 1.0s
            self.head_1500ms = nn.Linear(hidden_dim, 1)  # Risk at 1.5s
            self.head_ttc = nn.Sequential(               # Continuous TTC regression
                nn.Linear(hidden_dim, 1),
                nn.ReLU() # TTC is non-negative
            )

        def forward(self, x: torch.Tensor) -> dict:
            # x: (B, seq_len, 18)
            proj = self.layer_norm(F.relu(self.input_proj(x)))
            lstm_out, _ = self.lstm(proj) # (B, seq_len, hidden_dim * 2)
            context, attn_weights = self.attention(lstm_out) # (B, hidden_dim * 2)
            feat = self.fc_shared(context) # (B, hidden_dim)

            p_500 = torch.sigmoid(self.head_500ms(feat)).squeeze(-1)
            p_1000 = torch.sigmoid(self.head_1000ms(feat)).squeeze(-1)
            p_1500 = torch.sigmoid(self.head_1500ms(feat)).squeeze(-1)
            ttc = self.head_ttc(feat).squeeze(-1)

            return {
                "p_500ms": p_500,
                "p_1000ms": p_1000,
                "p_1500ms": p_1500,
                "pred_ttc": ttc,
                "attention_weights": attn_weights
            }
