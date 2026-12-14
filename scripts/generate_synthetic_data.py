import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import cv2
import numpy as np
import argparse
import pandas as pd

def create_synthetic_dashcam_video(
    output_path: str,
    scenario_type: str = "collision",
    fps: int = 30,
    duration_sec: int = 10,
    width: int = 1280,
    height: int = 720
):
    """
    Generates a realistic synthetic dashcam video clip with moving road actors
    for development, testing, and offline pipeline execution.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = fps * duration_sec
    conflict_frame = int(fps * 5.0) # incident at 5.0s

    for f in range(total_frames):
        # Create road scene background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Sky
        frame[0:int(height*0.45), :] = [50, 40, 30] # Dark blue/gray dusk sky
        
        # Road asphalt
        frame[int(height*0.45):, :] = [45, 45, 45]
        
        # Draw road perspective lines (lanes)
        horizon_y = int(height * 0.45)
        cx = width // 2
        cv2.line(frame, (cx, horizon_y), (int(width * 0.1), height), (220, 220, 220), 4) # Left boundary
        cv2.line(frame, (cx, horizon_y), (int(width * 0.9), height), (220, 220, 220), 4) # Right boundary
        
        # Dashed center line
        dash_phase = (f * 12) % 60
        for y_step in range(horizon_y, height, 60):
            y_start = y_step + dash_phase
            y_end = y_start + 30
            if y_start < height:
                cv2.line(frame, (cx, min(height, y_start)), (cx, min(height, y_end)), (30, 200, 240), 6)

        # Scenario Dynamics:
        if scenario_type == "collision":
            # Vehicle 1 (Lead car in front, slowing down)
            lead_y = int(horizon_y + 120 + min(f * 2.5, 260))
            lead_scale = max(0.4, (lead_y - horizon_y) / (height - horizon_y))
            car_w = int(140 * lead_scale)
            car_h = int(90 * lead_scale)
            car_x = int(cx - car_w // 2)

            # Vehicle 2 (Lateral intersecting vehicle cutting in)
            if f < conflict_frame:
                lat_x = int(width * 0.85 - (f / conflict_frame) * (width * 0.45))
                lat_y = int(horizon_y + 160 + (f / conflict_frame) * 100)
            else:
                lat_x = int(width * 0.40)
                lat_y = int(horizon_y + 260)
            
            lat_w = int(120 * lead_scale)
            lat_h = int(80 * lead_scale)

            # Draw Lead Car (Blue)
            cv2.rectangle(frame, (car_x, lead_y), (car_x + car_w, lead_y + car_h), (220, 100, 40), -1)
            cv2.putText(frame, "LEAD", (car_x, lead_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lead_scale, (255, 255, 255), 1)

            # Draw Lateral Crossing Car (Red)
            cv2.rectangle(frame, (lat_x, lat_y), (lat_x + lat_w, lat_y + lat_h), (50, 50, 220), -1)
            cv2.putText(frame, "CROSS", (lat_x, lat_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lead_scale, (255, 255, 255), 1)

            # Collision visual cue
            if abs(f - conflict_frame) < 15:
                cv2.circle(frame, ((car_x + lat_x) // 2 + car_w//2, lead_y + car_h//2), 40, (0, 165, 255), 3)

        elif scenario_type == "near_miss":
            # Vehicle 1 (Lead car hard braking)
            lead_y = int(horizon_y + 100 + (f * 1.5 if f < conflict_frame else conflict_frame * 1.5))
            lead_scale = max(0.4, (lead_y - horizon_y) / (height - horizon_y))
            car_w = int(140 * lead_scale)
            car_h = int(90 * lead_scale)
            
            # Swerve evasive maneuver
            swerve_offset = int(np.sin(max(0, f - conflict_frame + 10) * 0.2) * 80) if f >= conflict_frame - 10 else 0
            car_x = int(cx - car_w // 2 + swerve_offset)

            # Brake lights glowing red
            cv2.rectangle(frame, (car_x, lead_y), (car_x + car_w, lead_y + car_h), (200, 120, 40), -1)
            if f >= conflict_frame - 15:
                # Brake light discs
                cv2.circle(frame, (car_x + 10, lead_y + car_h - 15), int(8 * lead_scale), (0, 0, 255), -1)
                cv2.circle(frame, (car_x + car_w - 10, lead_y + car_h - 15), int(8 * lead_scale), (0, 0, 255), -1)
                cv2.putText(frame, "BRAKING", (car_x, lead_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lead_scale, (0, 0, 255), 2)

        else: # normal continuous driving
            lead_y = int(horizon_y + 140)
            lead_scale = 0.55
            car_w = int(140 * lead_scale)
            car_h = int(90 * lead_scale)
            car_x = cx - car_w // 2
            cv2.rectangle(frame, (car_x, lead_y), (car_x + car_w, lead_y + car_h), (180, 180, 50), -1)

        # On-screen HUD Telemetry
        timestamp_str = f"Time: {f / fps:.2f}s | Frame: {f:04d} | Scenario: {scenario_type.upper()}"
        cv2.putText(frame, timestamp_str, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)

        out.write(frame)

    out.release()
    print(f"[VIDEO] Generated synthetic video ({scenario_type}): {output_path}")

def generate_synthetic_dataset(output_dir: str):
    videos_dir = os.path.join(output_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    samples = [
        {"id": "0001", "name": "nexar_sample_collision_01.mp4", "type": "collision", "label": 1, "time": 5.0, "split": "train"},
        {"id": "0002", "name": "nexar_sample_nearmiss_02.mp4", "type": "near_miss", "label": 1, "time": 4.2, "split": "val"},
        {"id": "0003", "name": "nexar_sample_normal_03.mp4", "type": "normal", "label": 0, "time": 0.0, "split": "train"},
        {"id": "0004", "name": "nexar_sample_normal_04.mp4", "type": "normal", "label": 0, "time": 0.0, "split": "test"}
    ]

    for s in samples:
        video_file = os.path.join(videos_dir, s["name"])
        create_synthetic_dashcam_video(video_file, scenario_type=s["type"])

    # Create metadata.csv
    df = pd.DataFrame({
        "id": [s["id"] for s in samples],
        "video_name": [s["name"] for s in samples],
        "label": [s["label"] for s in samples],
        "incident_time": [s["time"] for s in samples],
        "camera_type": ["dashcam_1080p"] * len(samples),
        "split": [s["split"] for s in samples]
    })
    
    metadata_csv = os.path.join(output_dir, "metadata.csv")
    df.to_csv(metadata_csv, index=False)
    print(f"[DATA] Created metadata.csv with {len(df)} records at: {metadata_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic traffic video dataset")
    parser.add_argument("--output-dir", type=str, default="data/raw/nexar")
    args = parser.parse_args()
    generate_synthetic_dataset(args.output_dir)
