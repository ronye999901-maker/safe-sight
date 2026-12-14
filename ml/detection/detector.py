import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Optional


class ObjectDetector:
    """
    Road Actor Object Detector for SafeSight.
    Uses YOLOv8 (models/yolov8n.pt when available) with graceful fallback to CV contours.
    """
    COCO_CLASSES = {
        0: "pedestrian",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    def __init__(
        self,
        model_weights: Optional[str] = "models/yolov8n.pt",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45
    ):
        self.conf_thresh = confidence_threshold
        self.iou_thresh = iou_threshold
        self.yolo_model = None

        if model_weights and os.path.exists(model_weights):
            try:
                import tempfile
                os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
                from ultralytics import YOLO
                self.yolo_model = YOLO(model_weights)
                print(f"[OK] Loaded YOLO weights from: {model_weights}")
            except Exception as e:
                print(f"[WARN] Could not load YOLO: {e}. Using CV detector.")

    def _parse_yolo_result(self, result, frame_index: int) -> List[Dict[str, Any]]:
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in self.COCO_CLASSES:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                detections.append({
                    "frame_index": frame_index,
                    "class_id": cls_id,
                    "class_name": self.COCO_CLASSES[cls_id],
                    "confidence": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                })
        return detections

    def detect_batch(self, frames: List[np.ndarray], start_frame_index: int = 0) -> List[List[Dict[str, Any]]]:
        """Run batched detection across a list of OpenCV BGR frames."""
        if not frames:
            return []
        if self.yolo_model is not None:
            results = self.yolo_model(frames, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
            return [self._parse_yolo_result(res, start_frame_index + idx) for idx, res in enumerate(results)]
        return [self.detect_frame(frame, frame_index=start_frame_index + idx) for idx, frame in enumerate(frames)]

    def detect_frame(self, frame: np.ndarray, frame_index: int = 0) -> List[Dict[str, Any]]:
        """
        Runs detection on an OpenCV BGR image frame.
        Returns list of detection dictionaries:
        [{'frame_index': int, 'class_id': int, 'class_name': str, 'confidence': float, 'bbox': [x1, y1, x2, y2]}]
        """
        detections = []
        h, w, _ = frame.shape

        if self.yolo_model is not None:
            results = self.yolo_model(frame, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)[0]
            return self._parse_yolo_result(results, frame_index)

        # CV fallback detector when YOLO weights are not present
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 400 < area < (w * h * 0.4):
                x, y, bw, bh = cv2.boundingRect(cnt)
                if y + bh > h * 0.45 and bw > 25 and bh > 20:
                    aspect_ratio = bw / float(bh)
                    cls_name = "car" if aspect_ratio > 0.8 else "pedestrian"
                    cls_id = 2 if cls_name == "car" else 0
                    detections.append({
                        "frame_index": frame_index,
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "confidence": 0.88,
                        "bbox": [float(x), float(y), float(x + bw), float(y + bh)]
                    })

        return detections
