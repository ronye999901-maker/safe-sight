import os
import shutil
import pytest
from ml.datasets.frame_extractor import VideoFrameExtractor
from scripts.generate_synthetic_data import create_synthetic_dashcam_video

def test_frame_extractor_single_video(tmp_path):
    video_file = os.path.join(tmp_path, "test_clip.mp4")
    create_synthetic_dashcam_video(video_file, scenario_type="normal", fps=30, duration_sec=2, width=640, height=360)
    
    out_dir = os.path.join(tmp_path, "frames")
    extractor = VideoFrameExtractor(target_fps=10, target_resolution=(320, 180))
    manifest = extractor.extract(video_file, out_dir)
    
    assert manifest["extracted_frames_count"] == 20 # 2 sec * 10 fps = 20 frames
    assert os.path.exists(os.path.join(out_dir, "frame_000000.jpg"))
    assert os.path.exists(os.path.join(out_dir, "frame_index.json"))
