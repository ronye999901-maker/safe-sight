import os
import numpy as np
from ml.inference.pipeline import SafeSightInferencePipeline
from ml.explainability.explainer import SafeSightExplainer

def test_inference_pipeline_end_to_end():
    pipeline = SafeSightInferencePipeline(model_checkpoint="models/safesight_transformer_best.pt")
    video_path = "data/raw/nexar/videos/nexar_sample_collision_01.mp4"
    if os.path.exists(video_path):
        res = pipeline.process_video(video_path, target_fps=10)
        assert "max_risk_score" in res
        assert "timeline" in res
        assert len(res["timeline"]) > 0

def test_explainer():
    window = np.zeros((30, 18))
    window[-1, 10] = 1.2 # Critical TTC
    window[-1, 9] = 8.5  # High closing speed
    explanation = SafeSightExplainer.explain_instance(window, predicted_risk=0.89)
    assert "top_contributing_factors" in explanation
    assert len(explanation["top_contributing_factors"]) > 0
