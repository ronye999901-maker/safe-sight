import numpy as np
import pandas as pd
from ml.features.window_builder import TemporalWindowBuilder

def test_temporal_window_builder():
    builder = TemporalWindowBuilder(window_size=10, stride=1, horizon_1000ms_frames=5)
    
    # Generate 30 frames of synthetic feature rows
    rows = []
    for f in range(30):
        row = {"video_name": "clip_01", "frame_index": f, "track_id": 1, "class_name": "car", "min_ttc": 5.0, "heuristic_risk": 0.2}
        for d in range(18):
            row[f"feat_{d}"] = float(d)
        rows.append(row)
    
    feat_df = pd.DataFrame(rows)
    meta_df = pd.DataFrame([{"video_name": "clip_01.mp4", "is_collision": True, "event_time_sec": 2.0, "split": "train"}])
    
    tensors = builder.create_windows(feat_df, meta_df)
    assert "X" in tensors
    assert tensors["X"].shape == (21, 10, 18) # (30 - 10 + 1) = 21 windows
    assert len(tensors["y_1000ms"]) == 21
