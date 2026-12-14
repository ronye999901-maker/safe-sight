import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import cv2
import json
import glob
from ml.detection.detector import ObjectDetector


def run_detection_pipeline(frames_base_dir: str, output_dir: str, weights: str = "models/yolov8n.pt", batch_size: int = 16, skip_existing: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    detector = ObjectDetector(model_weights=weights, confidence_threshold=0.35)

    video_folders = sorted(d for d in glob.glob(os.path.join(frames_base_dir, "*")) if os.path.isdir(d))
    print(f"[START] Running Object Detection for {len(video_folders)} video directories (batch_size={batch_size})...", flush=True)

    for v_folder in video_folders:
        video_name = os.path.basename(v_folder)
        out_json_path = os.path.join(output_dir, f"{video_name}_detections.json")
        if skip_existing and os.path.exists(out_json_path):
            print(f"  [SKIP] {video_name} detections already exist", flush=True)
            continue
        frame_files = sorted(glob.glob(os.path.join(v_folder, "frame_*.jpg")))

        all_detections = []
        for start in range(0, len(frame_files), batch_size):
            batch_paths = frame_files[start:start + batch_size]
            batch_imgs = [cv2.imread(p) for p in batch_paths]
            valid_imgs = [img for img in batch_imgs if img is not None]
            if valid_imgs:
                batch_dets = detector.detect_batch(valid_imgs, start_frame_index=start)
                for dets in batch_dets:
                    all_detections.extend(dets)

        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "video_name": video_name,
                "total_frames_processed": len(frame_files),
                "total_detections": len(all_detections),
                "detections": all_detections
            }, f, indent=2)

        print(f"  [OK] {video_name}: {len(all_detections)} detections -> {out_json_path}", flush=True)

    print("[OK] Object detection pipeline complete!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=str, default="data/frames")
    parser.add_argument("--output-dir", type=str, default="data/processed/detections")
    parser.add_argument("--weights", type=str, default="models/yolov8n.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    run_detection_pipeline(args.frames_dir, args.output_dir, weights=args.weights, batch_size=args.batch_size, skip_existing=args.skip_existing)
