import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np

class HeuristicSurrogateBaseline:
    """
    Rule-based Surrogate Safety Metric Baseline.
    Predicts risk using physical Time-To-Collision (TTC) and closing speed thresholds.
    """
    def __init__(self, ttc_threshold_500ms: float = 1.5, ttc_threshold_1000ms: float = 2.5, ttc_threshold_1500ms: float = 4.0):
        self.ttc_500 = ttc_threshold_500ms
        self.ttc_1000 = ttc_threshold_1000ms
        self.ttc_1500 = ttc_threshold_1500ms

    def predict(self, X: np.ndarray) -> dict:
        """
        X shape: (N, seq_len, 18)
        Feature index 10: min_ttc
        Feature index 9: closing_speed
        """
        # Look at the most recent frame in window (seq_len - 1)
        latest_ttc = X[:, -1, 10]
        latest_closing = X[:, -1, 9]

        # Predict probabilities
        p_500 = np.where((latest_ttc <= self.ttc_500) & (latest_closing > 0.5), 0.85, 0.08)
        p_1000 = np.where((latest_ttc <= self.ttc_1000) & (latest_closing > 0.5), 0.80, 0.12)
        p_1500 = np.where((latest_ttc <= self.ttc_1500) & (latest_closing > 0.5), 0.75, 0.15)
        pred_ttc = np.clip(latest_ttc, 0.1, 10.0)

        return {
            "p_500ms": p_500,
            "p_1000ms": p_1000,
            "p_1500ms": p_1500,
            "pred_ttc": pred_ttc
        }
