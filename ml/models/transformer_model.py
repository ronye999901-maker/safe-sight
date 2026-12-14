import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 100):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe.unsqueeze(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pe[:, :x.size(1)]

    class SpatialTemporalTransformer(nn.Module):
        """
        SafeSight Spatial-Temporal Transformer Encoder with Multi-Task Output Heads.
        Input: (B, seq_len=30, input_dim=18)
        """
        def __init__(self, input_dim: int = 18, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.input_proj = nn.Linear(input_dim, d_model)
            self.pos_encoder = PositionalEncoding(d_model)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

            # Global Temporal Pooling & Prediction Heads
            self.fc_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            self.head_500ms = nn.Linear(d_model, 1)
            self.head_1000ms = nn.Linear(d_model, 1)
            self.head_1500ms = nn.Linear(d_model, 1)
            self.head_ttc = nn.Sequential(nn.Linear(d_model, 1), nn.ReLU())

        def forward(self, x: torch.Tensor) -> dict:
            # x: (B, seq_len, input_dim)
            proj = self.input_proj(x)
            pos_x = self.pos_encoder(proj)
            encoded = self.transformer(pos_x) # (B, seq_len, d_model)

            # Mean pooling over temporal sequence
            pooled = torch.mean(encoded, dim=1) # (B, d_model)
            feat = self.fc_head(pooled)

            p_500 = torch.sigmoid(self.head_500ms(feat)).squeeze(-1)
            p_1000 = torch.sigmoid(self.head_1000ms(feat)).squeeze(-1)
            p_1500 = torch.sigmoid(self.head_1500ms(feat)).squeeze(-1)
            ttc = self.head_ttc(feat).squeeze(-1)

            return {
                "p_500ms": p_500,
                "p_1000ms": p_1000,
                "p_1500ms": p_1500,
                "pred_ttc": ttc
            }
