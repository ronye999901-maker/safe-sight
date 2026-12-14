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
from ml.datasets.frame_extractor import VideoFrameExtractor

def extract_batch(input_dir: str, output_base_dir: str, target_fps: int = 10, width: int = 1280, height: int = 720, skip_existing: bool = False):
    extractor = VideoFrameExtractor(
        target_fps=target_fps,
        target_resolution=(width, height)
    )

    if os.path.isfile(input_dir):
        video_files = [input_dir]
    else:
        video_files = sorted(
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))
        )

    print(f"[VIDEO] Starting batch frame extraction for {len(video_files)} videos at {target_fps} FPS...")
    
    total_extracted = 0
    for v_path in video_files:
        video_name = os.path.splitext(os.path.basename(v_path))[0]
        video_out_dir = os.path.join(output_base_dir, video_name)
        if skip_existing and os.path.exists(os.path.join(video_out_dir, "frame_index.json")):
            print(f"  [SKIP] {video_name} frames already extracted")
            continue
        manifest = extractor.extract(v_path, video_out_dir)
        print(f"  ✓ {video_name}: Extracted {manifest['extracted_frames_count']} frames -> {video_out_dir}", flush=True)
        total_extracted += manifest['extracted_frames_count']

    print(f"[OK] Finished! Total frames extracted across batch: {total_extracted}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and normalize video frames")
    parser.add_argument("--input-dir", type=str, default="data/raw/nexar/videos")
    parser.add_argument("--output-dir", type=str, default="data/frames")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    extract_batch(args.input_dir, args.output_dir, args.fps, args.width, args.height, skip_existing=args.skip_existing)
