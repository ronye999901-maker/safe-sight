from typing import Dict, Any

class RiskService:
    """Business logic service for classifying surrogate metrics into risk tiers"""
    @staticmethod
    def classify_risk(ttc: float, pet: float = None) -> Dict[str, Any]:
        if ttc is not None and ttc < 1.5:
            return {"level": "CRITICAL", "score": 0.95, "alert": True}
        elif ttc is not None and ttc < 2.5:
            return {"level": "HIGH", "score": 0.75, "alert": True}
        elif ttc is not None and ttc < 4.0:
            return {"level": "MEDIUM", "score": 0.45, "alert": False}
        else:
            return {"level": "LOW", "score": 0.10, "alert": False}
