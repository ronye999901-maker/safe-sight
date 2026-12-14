import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
import cv2
import json
import torch
import numpy as np
from typing import Dict, List, Any, Optional
from ml.detection.detector import ObjectDetector
from ml.tracking.tracker import ByteTracker, compute_iou_matrix
from ml.features.feature_extractor import SpatiotemporalFeatureExtractor
from ml.models.transformer_model import SpatialTemporalTransformer


class SafeSightInferencePipeline:
    """
    End-to-End Real-Time Video Risk Inference Engine.
    Executes: Video Stream -> Frames -> YOLOv8 Detection -> ByteTrack -> 18D Features -> Temporal Transformer -> Risk Timeline.
    """

    def __init__(
        self,
        model_checkpoint: Optional[str] = "models/safesight_transformer_best.pt",
        scaler_path: Optional[str] = "models/feature_scaler.npz",
        yolo_weights: Optional[str] = "models/yolov8n.pt",
        window_size: int = 30,
    ):
        self.detector = ObjectDetector(model_weights=yolo_weights, confidence_threshold=0.35)
        self.feature_extractor = SpatiotemporalFeatureExtractor()
        self.window_size = window_size
        self.model = None
        self.scaler_mean = None
        self.scaler_std = None
        self.risk_threshold = 0.5

        config_path = os.path.join(os.path.dirname(model_checkpoint or "models"), "inference_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as cfg_f:
                    cfg = json.load(cfg_f)
                    self.risk_threshold = float(cfg.get("transformer_threshold", 0.5))
            except Exception:
                pass

        if scaler_path and os.path.exists(scaler_path):
            scaler = np.load(scaler_path)
            self.scaler_mean = scaler["mean"].astype(np.float32)
            self.scaler_std = scaler["std"].astype(np.float32)

        if model_checkpoint and os.path.exists(model_checkpoint):
            try:
                self.model = SpatialTemporalTransformer(input_dim=18, d_model=64, nhead=4, num_layers=2)
                self.model.load_state_dict(torch.load(model_checkpoint, map_location="cpu"))
                self.model.eval()
                print(f"[OK] Inference Engine loaded model weights: {model_checkpoint}")
            except Exception as e:
                print(f"[WARN] Could not load model checkpoint: {e}")

    def process_video(self, video_path: str, target_fps: int = 10) -> Dict[str, Any]:
        """Runs end-to-end inference on a video file and returns continuous risk timeline."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(round(native_fps / target_fps)))

        tracker = ByteTracker(iou_threshold=0.25, max_age=10, min_hits=2)
        all_tracks = []
        all_detections = []
        frame_idx = 0
        saved_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                dets = self.detector.detect_frame(frame, frame_index=saved_idx)
                tracked_objs = tracker.update(dets, frame_idx=saved_idx)
                if dets and tracked_objs:
                    det_boxes = np.array([d["bbox"] for d in dets], dtype=np.float32)
                    trk_boxes = np.array([t["bbox"] for t in tracked_objs], dtype=np.float32)
                    ious = compute_iou_matrix(det_boxes, trk_boxes)
                    for d_i, det in enumerate(dets):
                        best_t = int(np.argmax(ious[d_i]))
                        if ious[d_i, best_t] >= 0.3:
                            det["track_id"] = int(tracked_objs[best_t]["track_id"])
                all_detections.extend(dets)
                for obj in tracked_objs:
                    obj["frame_index"] = saved_idx
                    all_tracks.append(obj)
                saved_idx += 1

            frame_idx += 1
        cap.release()

        features_df = self.feature_extractor.extract_from_tracks(all_tracks, video_name=os.path.basename(video_path))

        timeline = []
        feat_cols = [f"feat_{i}" for i in range(18)]

        if not features_df.empty:
            grouped = features_df.groupby("frame_index")
            frame_indices = sorted(grouped.groups.keys())
            feat_matrix = np.array([grouped.get_group(idx)[feat_cols].mean().values for idx in frame_indices], dtype=np.float32)

            for idx in range(len(feat_matrix)):
                current_frame = frame_indices[idx]
                timestamp_sec = round(current_frame / target_fps, 2)

                if idx < self.window_size:
                    pad_len = self.window_size - (idx + 1)
                    pad_block = np.repeat(feat_matrix[0:1], pad_len, axis=0)
                    window_X = np.vstack([pad_block, feat_matrix[0:idx + 1]])
                else:
                    window_X = feat_matrix[idx - self.window_size + 1 : idx + 1]

                if self.model is not None:
                    norm_X = (window_X - self.scaler_mean) / self.scaler_std if self.scaler_mean is not None else window_X
                    with torch.no_grad():
                        tensor_in = torch.tensor(norm_X[np.newaxis, ...], dtype=torch.float32)
                        out = self.model(tensor_in)
                        risk_score = float(out["p_1000ms"][0].item())
                        pred_ttc = float(out["pred_ttc"][0].item())
                else:
                    risk_score = float(feat_matrix[idx, 17])
                    pred_ttc = float(feat_matrix[idx, 10])

                level = "CRITICAL" if risk_score > 0.8 else ("HIGH" if risk_score > 0.6 else ("MEDIUM" if risk_score > 0.35 else "LOW"))

                timeline.append({
                    "frame_number": current_frame,
                    "timestamp_sec": timestamp_sec,
                    "risk_score": round(risk_score, 3),
                    "risk_level": level,
                    "predicted_ttc_sec": round(pred_ttc, 2),
                    "active_actors": int(feat_matrix[idx, 15]),
                    "min_ttc_raw": round(float(feat_matrix[idx, 10]), 2),
                    "closing_speed_mps": round(float(feat_matrix[idx, 9]), 2),
                })

        max_risk = max([p["risk_score"] for p in timeline]) if timeline else 0.0
        critical_alerts = len([p for p in timeline if p["risk_level"] == "CRITICAL"])

        tracks_summary = []
        for trk in tracker.tracks:
            speeds = [h.get("speed", 0.0) for h in trk.history]
            tracks_summary.append({
                "track_id": int(trk.track_id),
                "class_name": trk.class_name,
                "start_frame": int(trk.start_frame),
                "end_frame": int(trk.last_frame),
                "avg_speed": round(sum(speeds) / max(1, len(speeds)), 2),
            })

        return {
            "video_path": video_path,
            "total_frames_processed": saved_idx,
            "detections_count": len(all_detections),
            "unique_tracks_count": len(tracker.tracks),
            "tracks_summary": tracks_summary,
            "detections": all_detections[:600],
            "max_risk_score": round(max_risk, 3),
            "critical_alerts_count": critical_alerts,
            "timeline": timeline,
        }
