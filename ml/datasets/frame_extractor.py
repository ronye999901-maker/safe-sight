import os
import cv2
import json
from typing import Dict, List, Optional, Tuple

class VideoFrameExtractor:
    """
    High-Performance Video Frame Extractor & Normalizer using OpenCV.
    Handles downsampling to target FPS, resolution resizing, and frame indexing.
    """
    def __init__(
        self,
        target_fps: Optional[int] = 10,
        target_resolution: Optional[Tuple[int, int]] = (1280, 720),
        jpeg_quality: int = 90
    ):
        self.target_fps = target_fps
        self.target_resolution = target_resolution
        self.jpeg_quality = jpeg_quality

    def extract(self, video_path: str, output_dir: str) -> Dict[str, any]:
        """
        Extracts frames from video_path into output_dir.
        Generates frame_index.json with frame metadata and timestamps.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video stream: {video_path}")

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_native_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_native_frames / native_fps if native_fps > 0 else 0.0

        # Determine sampling interval
        if self.target_fps and self.target_fps > 0 and self.target_fps < native_fps:
            frame_interval = int(round(native_fps / self.target_fps))
        else:
            frame_interval = 1

        extracted_frames: List[Dict[str, any]] = []
        frame_idx = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                # Resize if target resolution specified
                if self.target_resolution:
                    frame = cv2.resize(frame, self.target_resolution, interpolation=cv2.INTER_AREA)

                timestamp_sec = round(frame_idx / native_fps, 3)
                frame_filename = f"frame_{saved_count:06d}.jpg"
                frame_filepath = os.path.join(output_dir, frame_filename)

                # Write frame to disk
                cv2.imwrite(
                    frame_filepath,
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                )

                extracted_frames.append({
                    "frame_index": saved_count,
                    "native_frame_index": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "filename": frame_filename
                })
                saved_count += 1

            frame_idx += 1

        cap.release()

        manifest = {
            "video_path": os.path.abspath(video_path),
            "output_dir": os.path.abspath(output_dir),
            "native_fps": native_fps,
            "target_fps": self.target_fps or native_fps,
            "total_native_frames": total_native_frames,
            "extracted_frames_count": saved_count,
            "duration_sec": duration_sec,
            "resolution": list(self.target_resolution) if self.target_resolution else [orig_width, orig_height],
            "frames": extracted_frames
        }

        # Save metadata index
        manifest_path = os.path.join(output_dir, "frame_index.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return manifest
