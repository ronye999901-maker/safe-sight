import os
import pandas as pd
from ml.datasets.nexar.adapter import NexarDatasetAdapter
from scripts.generate_synthetic_data import generate_synthetic_dataset

def test_dataset_pipeline_end_to_end(tmp_path):
    dataset_dir = os.path.join(tmp_path, "nexar_test")
    generate_synthetic_dataset(dataset_dir)
    
    adapter = NexarDatasetAdapter(dataset_dir)
    raw_df = adapter.load_metadata()
    cdf = adapter.to_common_format(raw_df)
    
    assert len(cdf) == 4
    assert cdf["file_exists"].all()
    assert "collision" in cdf["event_type"].values
    assert "normal" in cdf["event_type"].values
