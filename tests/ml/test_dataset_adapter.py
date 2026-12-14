import pandas as pd
from ml.datasets.nexar.adapter import NexarDatasetAdapter

def test_nexar_adapter_empty():
    adapter = NexarDatasetAdapter(dataset_root="data/raw/nexar")
    empty_df = pd.DataFrame()
    cdf = adapter.to_common_format(empty_df)
    assert "video_id" in cdf.columns
    assert "event_type" in cdf.columns

def test_nexar_adapter_transformation():
    adapter = NexarDatasetAdapter(dataset_root="data/raw/nexar")
    raw_df = pd.DataFrame([
        {"id": "001", "video_name": "clip_001.mp4", "label": 1, "incident_time": 5.2},
        {"id": "002", "video_name": "clip_002.mp4", "label": 0, "incident_time": 0.0}
    ])
    cdf = adapter.to_common_format(raw_df)
    assert len(cdf) == 2
    assert cdf.iloc[0]["event_type"] == "collision"
    assert cdf.iloc[0]["is_collision"] == True
    assert cdf.iloc[1]["event_type"] == "normal"
    assert cdf.iloc[1]["is_collision"] == False


def test_nexar_adapter_kaggle_schema():
    adapter = NexarDatasetAdapter(dataset_root="data/raw/nexar")
    kaggle_df = pd.DataFrame([
        {"id": "00123", "target": 1, "time_of_event": 18.4, "time_of_alert": 16.9},
        {"id": "00124", "target": 0, "time_of_event": None, "time_of_alert": None},
    ])
    cdf = adapter.to_common_format(kaggle_df)
    assert len(cdf) == 2
    assert cdf.iloc[0]["video_name"] == "00123.mp4"
    assert cdf.iloc[0]["event_type"] == "collision"
    assert cdf.iloc[0]["event_time_sec"] == 18.4
    assert cdf.iloc[1]["event_type"] == "normal"
    assert cdf.iloc[1]["event_time_sec"] == 0.0
