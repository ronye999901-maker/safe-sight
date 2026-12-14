import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, mean_absolute_error


class SafeSightEvaluator:
    """
    Computes standard benchmark metrics across multi-horizon predictions:
    Accuracy, Precision, Recall, F1-Score, AUROC, and TTC MAE.
    """

    @staticmethod
    def find_optimal_threshold(y_true: np.ndarray, p_pred: np.ndarray) -> float:
        """Sweep probability cutoffs to find the threshold maximizing F1-score."""
        if len(np.unique(y_true)) < 2:
            return 0.5
        best_thresh = 0.5
        best_f1 = -1.0
        best_acc = -1.0
        candidates = np.unique(np.concatenate([
            np.linspace(0.05, 0.95, 91),
            np.quantile(p_pred, np.linspace(0.50, 0.99, 50)),
        ]))
        for thresh in candidates:
            y_pred = (p_pred >= thresh).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            acc = float(np.mean(y_true == y_pred))
            if (score > best_f1) or (abs(score - best_f1) < 1e-9 and acc > best_acc):
                best_f1 = score
                best_acc = acc
                best_thresh = float(thresh)
        return round(best_thresh, 3)

    @staticmethod
    def evaluate_predictions(preds: dict, targets: dict, threshold: float = 0.5) -> dict:
        results = {}

        for horizon in ["500ms", "1000ms", "1500ms"]:
            y_true = targets[f"y_{horizon}"]
            p_pred = preds[f"p_{horizon}"]
            y_pred = (p_pred >= threshold).astype(int)

            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            try:
                auc = roc_auc_score(y_true, p_pred)
            except ValueError:
                auc = 0.50

            acc = np.mean(y_true == y_pred)

            results[horizon] = {
                "accuracy": round(float(acc), 3),
                "precision": round(float(prec), 3),
                "recall": round(float(rec), 3),
                "f1_score": round(float(f1), 3),
                "auc_roc": round(float(auc), 3),
                "threshold": threshold,
            }

        # TTC Error on active conflict samples
        pred_ttc = preds["pred_ttc"]
        true_ttc = targets["y_ttc"]
        conflict_mask = true_ttc < 9.0
        if np.sum(conflict_mask) > 0:
            ttc_mae = mean_absolute_error(true_ttc[conflict_mask], pred_ttc[conflict_mask])
        else:
            ttc_mae = mean_absolute_error(true_ttc, pred_ttc)

        results["ttc_mae"] = round(float(ttc_mae), 3)
        return results
