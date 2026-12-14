import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import argparse
import pandas as pd
from ml.datasets.nexar.adapter import NexarDatasetAdapter

def inspect(dataset_dir: str):
    print("=" * 60)
    print(f"[METRICS] SafeSight Dataset Inspection: {dataset_dir}")
    print("=" * 60)

    adapter = NexarDatasetAdapter(dataset_dir)
    try:
        raw_df = adapter.load_metadata()
        cdf = adapter.to_common_format(raw_df)
    except Exception as e:
        print(f"[ERROR] Error loading dataset: {e}")
        return

    print(f"Total Video Records: {len(cdf)}")
    print(f"Existing on Disk: {cdf['file_exists'].sum()} / {len(cdf)}")
    
    print("\n[CLASSES] Class Distribution:")
    print(cdf["event_type"].value_counts().to_string())

    print("\n[SPLIT] Split Breakdown:")
    print(cdf["split"].value_counts().to_string())

    print("\n[TIME] Incident Timestamp Statistics (Collision events):")
    collision_times = cdf[cdf["is_collision"]]["event_time_sec"]
    if not collision_times.empty:
        print(f"  Mean Incident Time: {collision_times.mean():.2f}s")
        print(f"  Min Incident Time:  {collision_times.min():.2f}s")
        print(f"  Max Incident Time:  {collision_times.max():.2f}s")

    print("\n[RECORDS] Sample Records:")
    print(cdf[["video_id", "video_name", "event_type", "event_time_sec", "split"]].head().to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect dataset distribution and integrity")
    parser.add_argument("--dataset-dir", type=str, default="data/raw/nexar")
    args = parser.parse_args()
    inspect(args.dataset_dir)
