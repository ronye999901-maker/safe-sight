import pandas as pd
from ml.features.feature_extractor import SpatiotemporalFeatureExtractor

def test_spatiotemporal_feature_extractor():
    extractor = SpatiotemporalFeatureExtractor()
    
    mock_tracks = [
        {"frame_index": 0, "track_id": 1, "class_name": "car", "bbox": [100.0, 100.0, 200.0, 200.0], "velocity": [5.0, 0.0]},
        {"frame_index": 0, "track_id": 2, "class_name": "car", "bbox": [300.0, 100.0, 400.0, 200.0], "velocity": [-5.0, 0.0]},
        {"frame_index": 1, "track_id": 1, "class_name": "car", "bbox": [105.0, 100.0, 205.0, 200.0], "velocity": [5.0, 0.0]},
        {"frame_index": 1, "track_id": 2, "class_name": "car", "bbox": [295.0, 100.0, 395.0, 200.0], "velocity": [-5.0, 0.0]}
    ]
    
    df = extractor.extract_from_tracks(mock_tracks, video_name="test_video")
    assert len(df) == 4
    assert "feat_0" in df.columns
    assert "feat_17" in df.columns
    # Check that closing speed is positive (moving towards each other)
    row_t1_f0 = df[(df["frame_index"] == 0) & (df["track_id"] == 1)].iloc[0]
    assert row_t1_f0["feat_9"] > 0 # closing speed > 0
