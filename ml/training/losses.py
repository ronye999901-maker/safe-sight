import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class BinaryFocalLoss(nn.Module):
        """
        Focal Loss to address heavy class imbalance in near-miss datasets.
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
        """
        def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma

        def forward(self, pred_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            eps = 1e-7
            pred_probs = torch.clamp(pred_probs, eps, 1.0 - eps)
            targets = targets.float()

            pt = torch.where(targets == 1, pred_probs, 1.0 - pred_probs)
            alpha_factor = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
            focal_weight = alpha_factor * torch.pow(1.0 - pt, self.gamma)

            bce = -torch.log(pt)
            loss = focal_weight * bce
            return torch.mean(loss)

    class MultiTaskSafetyLoss(nn.Module):
        """
        Combined Multi-Task Loss:
        L = w_500 * FL(p_500, y_500) + w_1000 * FL(p_1000, y_1000) + w_1500 * FL(p_1500, y_1500) + w_ttc * SmoothL1(ttc, y_ttc)
        """
        def __init__(self, w_500: float = 1.0, w_1000: float = 1.5, w_1500: float = 1.0, w_ttc: float = 0.05, alpha: float = 0.80):
            super().__init__()
            self.focal = BinaryFocalLoss(alpha=alpha, gamma=2.0)
            self.smooth_l1 = nn.SmoothL1Loss()
            self.w_500 = w_500
            self.w_1000 = w_1000
            self.w_1500 = w_1500
            self.w_ttc = w_ttc

        def forward(self, preds: dict, targets: dict) -> tuple[torch.Tensor, dict]:
            loss_500 = self.focal(preds["p_500ms"], targets["y_500ms"])
            loss_1000 = self.focal(preds["p_1000ms"], targets["y_1000ms"])
            loss_1500 = self.focal(preds["p_1500ms"], targets["y_1500ms"])
            loss_ttc = self.smooth_l1(preds["pred_ttc"], targets["y_ttc"].float())

            total_loss = (
                self.w_500 * loss_500 +
                self.w_1000 * loss_1000 +
                self.w_1500 * loss_1500 +
                self.w_ttc * loss_ttc
            )

            metrics = {
                "loss_500": float(loss_500.item()),
                "loss_1000": float(loss_1000.item()),
                "loss_1500": float(loss_1500.item()),
                "loss_ttc": float(loss_ttc.item()),
                "total_loss": float(total_loss.item())
            }
            return total_loss, metrics
