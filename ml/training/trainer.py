import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
import numpy as np
from ml.training.losses import MultiTaskSafetyLoss

try:
    import torch
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
    from sklearn.metrics import roc_auc_score, f1_score
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class SafeSightTrainer:
    """
    Model Trainer for Bi-LSTM and Spatial-Temporal Transformer.
    """
    def __init__(self, model, lr: float = 0.001, weight_decay: float = 1e-2, noise_std: float = 0.05):
        self.model = model
        self.criterion = MultiTaskSafetyLoss()
        self.noise_std = noise_std
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if TORCH_AVAILABLE else None

    def train_epoch(self, dataloader) -> dict:
        self.model.train()
        total_losses = []

        for X_batch, y_500, y_1000, y_1500, y_ttc in dataloader:
            if self.noise_std > 0:
                X_batch = X_batch + torch.randn_like(X_batch) * self.noise_std
            self.optimizer.zero_grad()
            preds = self.model(X_batch)
            targets = {
                "y_500ms": y_500,
                "y_1000ms": y_1000,
                "y_1500ms": y_1500,
                "y_ttc": y_ttc
            }
            loss, metrics = self.criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_losses.append(metrics["total_loss"])

        return {"train_loss": float(np.mean(total_losses))}

    def evaluate(self, dataloader) -> dict:
        self.model.eval()
        total_losses = []
        all_probs = []
        all_targets = []
        with torch.no_grad():
            for X_batch, y_500, y_1000, y_1500, y_ttc in dataloader:
                preds = self.model(X_batch)
                targets = {
                    "y_500ms": y_500,
                    "y_1000ms": y_1000,
                    "y_1500ms": y_1500,
                    "y_ttc": y_ttc
                }
                _, metrics = self.criterion(preds, targets)
                total_losses.append(metrics["total_loss"])
                all_probs.append(preds["p_1000ms"].cpu().numpy())
                all_targets.append(y_1000.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
        val_auc = 0.5
        best_f1 = 0.0
        if len(np.unique(y_true)) >= 2:
            val_auc = float(roc_auc_score(y_true, y_prob))
            for th in np.linspace(0.1, 0.9, 17):
                best_f1 = max(best_f1, float(f1_score(y_true, (y_prob >= th).astype(int), zero_division=0)))

        return {
            "val_loss": float(np.mean(total_losses)),
            "val_auc": val_auc,
            "val_f1": best_f1,
        }

    def fit(self, train_data: dict, val_data: dict, epochs: int = 15, batch_size: int = 16, save_path: str = "models/best_model.pt"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        train_ds = TensorDataset(
            torch.tensor(train_data["X"]),
            torch.tensor(train_data["y_500ms"]),
            torch.tensor(train_data["y_1000ms"]),
            torch.tensor(train_data["y_1500ms"]),
            torch.tensor(train_data["y_ttc"])
        )
        val_ds = TensorDataset(
            torch.tensor(val_data["X"]),
            torch.tensor(val_data["y_500ms"]),
            torch.tensor(val_data["y_1000ms"]),
            torch.tensor(val_data["y_1500ms"]),
            torch.tensor(val_data["y_ttc"])
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, epochs))

        best_score = -1.0
        best_val_loss = float('inf')
        print(f"[START] Training model for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            train_res = self.train_epoch(train_loader)
            val_res = self.evaluate(val_loader)
            scheduler.step()

            score = val_res["val_auc"]
            improved = (score > best_score) or (abs(score - best_score) < 1e-9 and val_res["val_loss"] < best_val_loss)
            if improved:
                best_score = score
                best_val_loss = val_res["val_loss"]
                torch.save(self.model.state_dict(), save_path)
                saved_tag = "[SAVED]"
            else:
                saved_tag = ""

            if epoch % 5 == 0 or epoch == epochs or saved_tag:
                print(
                    f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_res['train_loss']:.4f} | "
                    f"Val Loss: {val_res['val_loss']:.4f} | Val AUC: {val_res['val_auc']:.3f} | "
                    f"Val F1: {val_res['val_f1']:.3f} {saved_tag}"
                )

        print(f"[OK] Training complete. Best model saved to: {save_path}")
