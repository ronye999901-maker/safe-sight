import numpy as np
import torch
from ml.models.baseline import HeuristicSurrogateBaseline
from ml.models.lstm_model import BiLSTMWithAttention
from ml.models.transformer_model import SpatialTemporalTransformer

def test_heuristic_baseline():
    X = np.zeros((5, 30, 18))
    X[:, -1, 10] = [1.2, 2.0, 3.5, 6.0, 8.0] # TTC values
    X[:, -1, 9] = 2.0 # Positive closing speed
    
    baseline = HeuristicSurrogateBaseline()
    preds = baseline.predict(X)
    assert len(preds["p_500ms"]) == 5
    assert preds["p_500ms"][0] > 0.5 # Critical TTC 1.2s -> positive risk

def test_bilstm_forward_pass():
    model = BiLSTMWithAttention(input_dim=18, hidden_dim=32, num_layers=1)
    x = torch.randn(4, 30, 18)
    out = model(x)
    assert "p_500ms" in out
    assert "p_1000ms" in out
    assert "p_1500ms" in out
    assert "pred_ttc" in out
    assert out["p_500ms"].shape == (4,)
    assert out["pred_ttc"].shape == (4,)

def test_transformer_forward_pass():
    model = SpatialTemporalTransformer(input_dim=18, d_model=32, nhead=2, num_layers=1)
    x = torch.randn(4, 30, 18)
    out = model(x)
    assert out["p_1000ms"].shape == (4,)
