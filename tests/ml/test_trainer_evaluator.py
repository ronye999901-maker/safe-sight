import numpy as np
import torch
from ml.training.losses import BinaryFocalLoss, MultiTaskSafetyLoss
from ml.evaluation.evaluator import SafeSightEvaluator

def test_focal_loss():
    criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)
    preds = torch.tensor([0.9, 0.1])
    targets = torch.tensor([1, 0])
    loss = criterion(preds, targets)
    assert loss.item() > 0.0

def test_evaluator():
    preds = {
        "p_500ms": np.array([0.9, 0.1, 0.8, 0.2]),
        "p_1000ms": np.array([0.95, 0.15, 0.85, 0.25]),
        "p_1500ms": np.array([0.98, 0.2, 0.9, 0.3]),
        "pred_ttc": np.array([1.2, 8.0, 1.5, 9.0])
    }
    targets = {
        "y_500ms": np.array([1, 0, 1, 0]),
        "y_1000ms": np.array([1, 0, 1, 0]),
        "y_1500ms": np.array([1, 0, 1, 0]),
        "y_ttc": np.array([1.0, 10.0, 1.5, 10.0])
    }
    eval_res = SafeSightEvaluator.evaluate_predictions(preds, targets)
    assert eval_res["1000ms"]["f1_score"] == 1.0
    assert eval_res["1000ms"]["accuracy"] == 1.0
