import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import numpy as np
import pandas as pd
from ml.features.window_builder import TemporalWindowBuilder
from ml.datasets.nexar.adapter import NexarDatasetAdapter

def create_windows_pipeline(features_path: str, dataset_dir: str, output_path: str, window_size: int = 30, stride: int = 2):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"[START] Building sliding temporal sequence tensors (W={window_size}, Stride={stride})...")

    features_df = pd.read_csv(features_path, dtype={"video_name": str})
    adapter = NexarDatasetAdapter(dataset_dir)
    raw_df = adapter.load_metadata()
    cdf = adapter.to_common_format(raw_df)

    builder = TemporalWindowBuilder(window_size=window_size, stride=stride)
    tensor_data = builder.create_windows(features_df, cdf)

    np.savez_compressed(
        output_path,
        X=tensor_data["X"],
        y_500ms=tensor_data["y_500ms"],
        y_1000ms=tensor_data["y_1000ms"],
        y_1500ms=tensor_data["y_1500ms"],
        y_ttc=tensor_data["y_ttc"],
        video_names=tensor_data["video_names"],
        splits=tensor_data["splits"]
    )

    X_shape = tensor_data["X"].shape
    print(f"[OK] Generated {X_shape[0]} temporal windows with shape {X_shape}")
    print(f"  - 500ms Risk Positives:  {int(np.sum(tensor_data['y_500ms']))} / {len(tensor_data['y_500ms'])}")
    print(f"  - 1000ms Risk Positives: {int(np.sum(tensor_data['y_1000ms']))} / {len(tensor_data['y_1000ms'])}")
    print(f"  - 1500ms Risk Positives: {int(np.sum(tensor_data['y_1500ms']))} / {len(tensor_data['y_1500ms'])}")
    print(f"[OK] Saved compressed tensor dataset to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-path", type=str, default="data/features/kinematic_features.csv")
    parser.add_argument("--dataset-dir", type=str, default="data/raw/nexar")
    parser.add_argument("--output-path", type=str, default="data/features/temporal_windows.npz")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()

    create_windows_pipeline(args.features_path, args.dataset_dir, args.output_path, args.window_size, args.stride)
