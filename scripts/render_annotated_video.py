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
from collections import defaultdict

def render_demo(frames_dir: str, tracks_json_path: str, output_video_path: str, fps: int = 10):
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    with open(tracks_json_path, "r", encoding="utf-8") as f:
        track_data = json.load(f)

    tracks_by_frame = defaultdict(list)
    for t in track_data["tracks"]:
        tracks_by_frame[t["frame_index"]].append(t)

    frame_files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
    if not frame_files:
        print(f"[ERROR] No frames found in {frames_dir}")
        return

    first_frame = cv2.imread(frame_files[0])
    h, w, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

    colors = [
        (59, 130, 246),  # Blue
        (239, 68, 68),   # Red
        (16, 185, 129),  # Green
        (245, 158, 11),  # Amber
        (168, 85, 247)   # Purple
    ]

    print(f"[START] Rendering annotated tracking video -> {output_video_path}")
    for idx, f_path in enumerate(frame_files):
        frame = cv2.imread(f_path)
        active_tracks = tracks_by_frame.get(idx, [])

        for t in active_tracks:
            tid = t["track_id"]
            color = colors[tid % len(colors)]
            bbox = [int(b) for b in t["bbox"]]
            x1, y1, x2, y2 = bbox

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label banner
            label = f"ID:{tid} {t['class_name'].upper()} v:{t['speed']:.1f}px/f"
            cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + len(label)*9, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # Draw motion velocity vector
            vx, vy = t.get("velocity", [0, 0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.arrowedLine(frame, (cx, cy), (int(cx + vx * 3), int(cy + vy * 3)), (0, 255, 255), 2, tipLength=0.3)

        # Draw HUD info
        cv2.putText(frame, f"SafeSight MOT Engine | Frame: {idx:03d} | Active Tracks: {len(active_tracks)}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)

        out.write(frame)

    out.release()
    print(f"[OK] Annotated demo video created: {output_video_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=str, default="data/frames/nexar_sample_collision_01")
    parser.add_argument("--tracks-path", type=str, default="data/processed/tracks/nexar_sample_collision_01_tracks.json")
    parser.add_argument("--output-path", type=str, default="data/processed/demo_annotated_collision.mp4")
    args = parser.parse_args()

    render_demo(args.frames_dir, args.tracks_path, args.output_path)
