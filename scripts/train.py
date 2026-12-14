import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import numpy as np
import torch
from ml.models.lstm_model import BiLSTMWithAttention
from ml.models.transformer_model import SpatialTemporalTransformer
from ml.training.trainer import SafeSightTrainer


def compute_and_save_scaler(X_train: np.ndarray, scaler_path: str = "models/feature_scaler.npz") -> tuple[np.ndarray, np.ndarray]:
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = np.where(flat.std(axis=0) < 1e-6, 1.0, flat.std(axis=0)).astype(np.float32)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    np.savez(scaler_path, mean=mean, std=std)
    print(f"[OK] Saved feature scaler to: {scaler_path}")
    return mean, std


def main(model_name: str, tensor_path: str, epochs: int, batch_size: int, lr: float):
    print(f"[START] Training SafeSight Model: {model_name} on {tensor_path}")
    data = np.load(tensor_path)

    X = data["X"].astype(np.float32)
    y_500 = data["y_500ms"]
    y_1000 = data["y_1000ms"]
    y_1500 = data["y_1500ms"]
    y_ttc = data["y_ttc"]
    splits = data["splits"]

    train_mask = (splits == "train") | (splits == "")
    val_mask = splits == "val"

    if np.sum(val_mask) == 0:
        val_mask = ~train_mask
    if np.sum(val_mask) == 0:
        val_mask = train_mask

    mean, std = compute_and_save_scaler(X[train_mask])
    X_norm = ((X - mean) / std).astype(np.float32)

    train_data = {
        "X": X_norm[train_mask],
        "y_500ms": y_500[train_mask],
        "y_1000ms": y_1000[train_mask],
        "y_1500ms": y_1500[train_mask],
        "y_ttc": y_ttc[train_mask],
    }
    val_data = {
        "X": X_norm[val_mask],
        "y_500ms": y_500[val_mask],
        "y_1000ms": y_1000[val_mask],
        "y_1500ms": y_1500[val_mask],
        "y_ttc": y_ttc[val_mask],
    }

    if model_name == "BiLSTM_Attention":
        model = BiLSTMWithAttention(input_dim=18, hidden_dim=64, num_layers=2, dropout=0.25)
        save_path = "models/safesight_bilstm_best.pt"
    else:
        model = SpatialTemporalTransformer(input_dim=18, d_model=64, nhead=4, num_layers=2, dropout=0.2)
        save_path = "models/safesight_transformer_best.pt"

    trainer = SafeSightTrainer(model, lr=lr)
    trainer.fit(train_data, val_data, epochs=epochs, batch_size=batch_size, save_path=save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="BiLSTM_Attention", choices=["BiLSTM_Attention", "Transformer"])
    parser.add_argument("--tensor-path", type=str, default="data/features/temporal_windows.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    main(args.model, args.tensor_path, args.epochs, args.batch_size, args.lr)
