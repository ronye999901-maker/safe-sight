import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class TemporalWindowBuilder:
    """
    Builds rolling 3D sequence tensors (N, seq_len, feature_dim) paired with
    multi-horizon risk classification and continuous TTC regression targets.
    """
    def __init__(
        self,
        window_size: int = 30, # 3.0s window at 10 FPS
        stride: int = 2,
        horizon_500ms_frames: int = 5,
        horizon_1000ms_frames: int = 10,
        horizon_1500ms_frames: int = 15
    ):
        self.window_size = window_size
        self.stride = stride
        self.h_500 = horizon_500ms_frames
        self.h_1000 = horizon_1000ms_frames
        self.h_1500 = horizon_1500ms_frames

    def create_windows(
        self,
        features_df: pd.DataFrame,
        metadata_df: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Converts feature dataframe and incident metadata into training sequence tensors.
        Returns dictionary containing:
        - 'X': (N, window_size, 18) float32 feature sequences
        - 'y_500ms': (N,) int64 binary risk labels (within 0.5s)
        - 'y_1000ms': (N,) int64 binary risk labels (within 1.0s)
        - 'y_1500ms': (N,) int64 binary risk labels (within 1.5s)
        - 'y_ttc': (N,) float32 future min TTC values
        - 'video_names': (N,) array of source video identifiers
        """
        feat_cols = [f"feat_{i}" for i in range(18)]

        # Map video_name to metadata: is_collision, event_time_sec
        meta_dict = {}
        for _, row in metadata_df.iterrows():
            v_name = os.path.splitext(str(row["video_name"]))[0]
            meta_dict[v_name] = {
                "is_collision": bool(row.get("is_collision", False) or row.get("label", 0) == 1),
                "event_time_sec": float(row.get("event_time_sec", row.get("incident_time", 5.0))),
                "split": str(row.get("split", "train"))
            }

        X_list = []
        y_500_list = []
        y_1000_list = []
        y_1500_list = []
        y_ttc_list = []
        video_ids_list = []
        splits_list = []

        # Process each video stream separately
        features_df = features_df.copy()
        features_df["video_name"] = features_df["video_name"].astype(str)
        for v_name, group in features_df.groupby("video_name"):
            v_name = str(v_name)
            meta = meta_dict.get(v_name, {"is_collision": False, "event_time_sec": 0.0, "split": "train"})
            is_collision = meta["is_collision"]
            incident_frame = int(meta["event_time_sec"] * 10) # 10 FPS frame index

            # Sort by frame index
            group = group.sort_values("frame_index")
            
            # Aggregate frame-level scene feature matrix
            frame_features = group.groupby("frame_index")[feat_cols].mean()
            frame_indices = frame_features.index.values
            feat_matrix = frame_features.values # (num_frames, 18)

            total_frames = len(feat_matrix)
            if total_frames < self.window_size:
                continue

            for start_idx in range(0, total_frames - self.window_size + 1, self.stride):
                end_idx = start_idx + self.window_size
                window_X = feat_matrix[start_idx:end_idx]
                last_frame_idx = frame_indices[end_idx - 1]

                # Determine target labels based on future horizons
                # If collision video, check if incident_frame falls in [last_frame_idx, last_frame_idx + horizon]
                if is_collision and incident_frame > 0:
                    y_500 = 1 if (0 <= (incident_frame - last_frame_idx) <= self.h_500) else 0
                    y_1000 = 1 if (0 <= (incident_frame - last_frame_idx) <= self.h_1000) else 0
                    y_1500 = 1 if (0 <= (incident_frame - last_frame_idx) <= self.h_1500) else 0
                    
                    time_to_incident_sec = max(0.1, (incident_frame - last_frame_idx) / 10.0)
                    y_ttc = min(10.0, time_to_incident_sec) if y_1500 == 1 else 10.0
                else:
                    y_500, y_1000, y_1500 = 0, 0, 0
                    y_ttc = 10.0

                X_list.append(window_X)
                y_500_list.append(y_500)
                y_1000_list.append(y_1000)
                y_1500_list.append(y_1500)
                y_ttc_list.append(y_ttc)
                video_ids_list.append(v_name)
                splits_list.append(meta["split"])

        return {
            "X": np.array(X_list, dtype=np.float32),
            "y_500ms": np.array(y_500_list, dtype=np.int64),
            "y_1000ms": np.array(y_1000_list, dtype=np.int64),
            "y_1500ms": np.array(y_1500_list, dtype=np.int64),
            "y_ttc": np.array(y_ttc_list, dtype=np.float32),
            "video_names": np.array(video_ids_list),
            "splits": np.array(splits_list)
        }
