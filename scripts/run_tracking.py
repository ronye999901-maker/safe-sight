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
from collections import defaultdict
from ml.tracking.tracker import ByteTracker

def run_tracking_pipeline(detections_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    det_files = glob.glob(os.path.join(detections_dir, "*_detections.json"))
    print(f"[START] Running Multi-Object Tracking for {len(det_files)} detection manifests...")

    for d_file in det_files:
        with open(d_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        video_name = data["video_name"]
        detections = data["detections"]

        # Group detections by frame index
        frames_dict = defaultdict(list)
        for det in detections:
            frames_dict[det["frame_index"]].append(det)

        tracker = ByteTracker(iou_threshold=0.25, max_age=10, min_hits=2)
        all_tracks = []
        max_frame = max(frames_dict.keys()) if frames_dict else 0

        for f_idx in range(max_frame + 1):
            frame_dets = frames_dict.get(f_idx, [])
            tracked_objects = tracker.update(frame_dets, f_idx)
            for obj in tracked_objects:
                obj["frame_index"] = f_idx
                all_tracks.append(obj)

        out_tracks_path = os.path.join(output_dir, f"{video_name}_tracks.json")
        with open(out_tracks_path, "w", encoding="utf-8") as f:
            json.dump({
                "video_name": video_name,
                "total_tracked_instances": len(all_tracks),
                "unique_tracks_count": len(tracker.tracks),
                "tracks": all_tracks
            }, f, indent=2)

        print(f"  [OK] {video_name}: {len(tracker.tracks)} unique tracks, {len(all_tracks)} instances -> {out_tracks_path}")

    print("[OK] Multi-Object Tracking pipeline complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections-dir", type=str, default="data/processed/detections")
    parser.add_argument("--output-dir", type=str, default="data/processed/tracks")
    args = parser.parse_args()
    run_tracking_pipeline(args.detections_dir, args.output_dir)
