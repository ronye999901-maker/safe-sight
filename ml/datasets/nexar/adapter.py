import os
import cv2
import pandas as pd
from typing import Optional, Dict, Any
from ml.datasets.base_adapter import BaseDatasetAdapter


class NexarDatasetAdapter(BaseDatasetAdapter):
    """
    Adapter for the Nexar Collision / Near-Miss Video Dataset.
    Supports both SafeSight metadata.csv and Kaggle Nexar train.csv schemas,
    standardizing raw metadata into SafeSight Common Data Format (CDF).
    """

    def __init__(self, dataset_root: str = "data/raw/nexar"):
        super().__init__(dataset_root)
        self.videos_dir = os.path.join(self.dataset_root, "videos")

    def load_metadata(self, metadata_path: Optional[str] = None) -> pd.DataFrame:
        if metadata_path is None:
            meta_csv = os.path.join(self.dataset_root, "metadata.csv")
            kaggle_csv = os.path.join(self.dataset_root, "train.csv")
            metadata_path = meta_csv if os.path.exists(meta_csv) else kaggle_csv

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Nexar metadata file not found at: {metadata_path}")

        self.metadata = pd.read_csv(metadata_path, dtype={"id": str})
        return self.metadata

    def _resolve_video_path(self, video_name: str) -> str:
        candidates = [
            os.path.join(self.videos_dir, video_name),
            os.path.join(self.dataset_root, "train", video_name),
            os.path.join(self.dataset_root, "train", "positive", video_name),
            os.path.join(self.dataset_root, "train", "negative", video_name),
        ]
        for path in candidates:
            if os.path.exists(path):
                return os.path.abspath(path)
        return os.path.abspath(candidates[0])

    def to_common_format(self, raw_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if raw_df is None:
            raw_df = self.metadata if self.metadata is not None else self.load_metadata()

        if raw_df.empty:
            return pd.DataFrame(columns=[
                "video_id", "video_name", "video_path", "duration_sec", "event_type",
                "event_time_sec", "is_collision", "split", "file_exists"
            ])

        cdf = pd.DataFrame()
        cdf["video_id"] = raw_df["id"].astype(str)

        if "video_name" in raw_df.columns:
            cdf["video_name"] = raw_df["video_name"].astype(str)
        else:
            cdf["video_name"] = raw_df["id"].astype(str).apply(
                lambda x: x if x.endswith(".mp4") else f"{x}.mp4"
            )

        cdf["video_path"] = cdf["video_name"].apply(self._resolve_video_path)
        cdf["duration_sec"] = 10.0  # Default clip duration

        label_col = "label" if "label" in raw_df.columns else "target"
        labels = pd.to_numeric(raw_df[label_col], errors="coerce").fillna(0).astype(int)
        cdf["event_type"] = labels.apply(lambda l: "collision" if l == 1 else "normal")

        if "incident_time" in raw_df.columns:
            event_times = raw_df["incident_time"]
        elif "time_of_event" in raw_df.columns:
            event_times = raw_df["time_of_event"]
        else:
            event_times = 5.0
        cdf["event_time_sec"] = pd.to_numeric(event_times, errors="coerce").fillna(0.0)

        cdf["is_collision"] = labels == 1
        cdf["split"] = raw_df["split"] if "split" in raw_df.columns else "train"
        cdf["file_exists"] = cdf["video_path"].apply(os.path.exists)

        return cdf

    def get_video_path(self, video_id: str) -> str:
        cdf = self.to_common_format()
        row = cdf[cdf["video_id"] == str(video_id)]
        if row.empty:
            raise KeyError(f"Video ID '{video_id}' not found in metadata")
        return row.iloc[0]["video_path"]

    def get_video_properties(self, video_id: str) -> Dict[str, Any]:
        path = self.get_video_path(video_id)
        if not os.path.exists(path):
            return {"exists": False}

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()

        return {
            "exists": True,
            "path": path,
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_sec": duration,
        }
