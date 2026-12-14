from abc import ABC, abstractmethod
from typing import Dict, List, Any
import pandas as pd

class BaseDatasetAdapter(ABC):
    """
    Abstract Base Class for Dataset Adapters.
    Standardizes ingestion across Nexar, DoTA, DADA-2000, and CCD datasets
    into the SafeSight Common Data Format (CDF).
    """
    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        self.metadata = None

    @abstractmethod
    def load_metadata(self, metadata_path: str) -> pd.DataFrame:
        """Load raw dataset metadata into a unified DataFrame"""
        pass

    @abstractmethod
    def to_common_format(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert raw schema to SafeSight Common Data Format:
        [video_id, video_path, duration_sec, event_type, event_start_sec, event_end_sec, risk_label]
        """
        pass

    @abstractmethod
    def get_video_path(self, video_id: str) -> str:
        """Resolve local filesystem path for a specific video ID"""
        pass
