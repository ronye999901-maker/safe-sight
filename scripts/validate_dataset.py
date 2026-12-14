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
from ml.datasets.nexar.adapter import NexarDatasetAdapter

def validate(dataset_dir: str) -> bool:
    print(f"[TEST] Validating dataset integrity in: {dataset_dir}")
    adapter = NexarDatasetAdapter(dataset_dir)
    try:
        raw_df = adapter.load_metadata()
        cdf = adapter.to_common_format(raw_df)
    except Exception as e:
        print(f"[ERROR] Validation FAILED: {e}")
        return False

    errors = []
    
    # 1. Missing columns check
    required_cols = {"video_id", "video_name", "video_path", "event_type", "is_collision"}
    missing = required_cols - set(cdf.columns)
    if missing:
        errors.append(f"Missing required columns: {missing}")

    # 2. File existence check
    missing_files = cdf[~cdf["file_exists"]]
    if not missing_files.empty:
        errors.append(f"{len(missing_files)} video files referenced in metadata do not exist on disk.")

    # 3. Label check
    invalid_labels = cdf[~cdf["event_type"].isin(["normal", "near_miss", "collision"])]
    if not invalid_labels.empty:
        errors.append(f"{len(invalid_labels)} rows have invalid event_type labels.")

    if errors:
        print(f"[ERROR] Validation FAILED with {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
        return False

    print("[OK] All validation checks PASSED successfully!")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="data/raw/nexar")
    args = parser.parse_args()
    validate(args.dataset_dir)
