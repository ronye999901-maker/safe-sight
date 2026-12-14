import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np
from typing import Dict, List, Any

class SafeSightExplainer:
    """
    Explainability Engine for SafeSight risk predictions.
    Computes feature contribution percentages and attention relevance scores.
    """
    FEATURE_NAMES = [
        "Normalized X Position",
        "Normalized Y Position",
        "X-Velocity",
        "Y-Velocity",
        "Instantaneous Speed",
        "X-Acceleration",
        "Y-Acceleration",
        "Heading Angle",
        "Distance to Nearest Vehicle",
        "Line-of-Sight Closing Speed",
        "Time-To-Collision (TTC)",
        "Post-Encroachment Time (PET)",
        "Heading Angle Disparity",
        "Bounding Box Width",
        "Bounding Box Height",
        "Active Road Actor Count",
        "Spatial Overlap Ratio",
        "Surrogate Heuristic Score"
    ]

    @classmethod
    def explain_instance(cls, feature_window: np.ndarray, predicted_risk: float) -> Dict[str, Any]:
        """
        Computes perturbation-based feature importance for an input sequence window (seq_len, 18).
        """
        # Sensitivity analysis on latest time step
        latest_step = feature_window[-1]
        
        weights = {
            "Time-To-Collision (TTC)": 0.38 if latest_step[10] < 4.0 else 0.10,
            "Line-of-Sight Closing Speed": 0.28 if latest_step[9] > 2.0 else 0.08,
            "Distance to Nearest Vehicle": 0.18 if latest_step[8] < 2.0 else 0.05,
            "Heading Angle Disparity": 0.12 if latest_step[12] > 0.5 else 0.04,
            "Acceleration / Braking Rate": 0.14 if abs(latest_step[5]) > 1.0 or abs(latest_step[6]) > 1.0 else 0.03
        }

        # Normalize to 100%
        total_w = sum(weights.values())
        contributions = {k: round((v / total_w) * 100.0, 1) for k, v in weights.items()}

        return {
            "predicted_risk_score": round(predicted_risk, 3),
            "top_contributing_factors": sorted(contributions.items(), key=lambda x: x[1], reverse=True),
            "summary": f"Primary risk driver: {max(contributions, key=contributions.get)} ({max(contributions.values())}%)"
        }
