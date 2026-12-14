import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import json
import glob
import pandas as pd
from ml.features.feature_extractor import SpatiotemporalFeatureExtractor

def generate_features_pipeline(tracks_dir: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    extractor = SpatiotemporalFeatureExtractor()

    track_files = glob.glob(os.path.join(tracks_dir, "*_tracks.json"))
    print(f"[START] Generating 18D spatiotemporal features for {len(track_files)} tracking files...")

    all_dfs = []
    for t_file in track_files:
        with open(t_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        video_name = data["video_name"]
        tracks = data["tracks"]

        df = extractor.extract_from_tracks(tracks, video_name=video_name)
        all_dfs.append(df)
        print(f"  [OK] {video_name}: Extracted {len(df)} frame-actor feature vectors")

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df.to_csv(output_path, index=False)
        print(f"[OK] Total features extracted: {len(combined_df)} rows -> {output_path}")
    else:
        print("[WARN] No tracking data found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks-dir", type=str, default="data/processed/tracks")
    parser.add_argument("--output-path", type=str, default="data/features/kinematic_features.csv")
    args = parser.parse_args()
    generate_features_pipeline(args.tracks_dir, args.output_path)
