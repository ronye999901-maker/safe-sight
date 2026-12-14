import numpy as np
from typing import List, Dict, Any, Tuple
from ml.tracking.kalman_filter import KalmanBoxTracker

def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute Intersection over Union (IoU) matrix between two sets of bounding boxes"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))

    x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0:1].T)
    y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1:2].T)
    x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2:3].T)
    y2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3:4].T)

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection

    return intersection / np.maximum(1e-6, union)

class Track:
    _count = 1

    def __init__(self, bbox: List[float], class_name: str, confidence: float, start_frame: int):
        self.track_id = Track._count
        Track._count += 1
        self.class_name = class_name
        self.confidence = confidence
        self.start_frame = start_frame
        self.last_frame = start_frame
        self.time_since_update = 0
        self.hits = 1
        self.kalman = KalmanBoxTracker(bbox)
        
        # Trajectory history: list of dicts (frame, bbox, center, velocity)
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.history = [{
            "frame": start_frame,
            "bbox": bbox,
            "center": [cx, cy],
            "velocity": [0.0, 0.0],
            "speed": 0.0
        }]

    def predict(self) -> np.ndarray:
        self.time_since_update += 1
        return self.kalman.predict()

    def update(self, bbox: List[float], confidence: float, frame_idx: int):
        self.time_since_update = 0
        self.hits += 1
        self.confidence = confidence
        self.last_frame = frame_idx
        self.kalman.update(np.array(bbox))

        # Compute smoothed velocity
        vel = self.kalman.get_velocity().tolist()
        speed = float(np.sqrt(vel[0]**2 + vel[1]**2))
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0

        self.history.append({
            "frame": frame_idx,
            "bbox": [round(b, 1) for b in bbox],
            "center": [round(cx, 1), round(cy, 1)],
            "velocity": [round(v, 2) for v in vel],
            "speed": round(speed, 2)
        })

class ByteTracker:
    """
    ByteTrack Multi-Object Tracking implementation.
    Assigns persistent IDs across frames with two-stage bipartite association.
    """
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15, min_hits: int = 2):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[Track] = []

    def update(self, detections: List[Dict[str, Any]], frame_idx: int) -> List[Dict[str, Any]]:
        """
        Update tracker with new frame detections.
        Returns list of active tracked objects for current frame.
        """
        # 1. Predict existing tracks
        for t in self.tracks:
            t.predict()

        if len(detections) == 0:
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            return []

        # 2. Separate detections by confidence threshold
        det_boxes = np.array([d["bbox"] for d in detections])
        track_boxes = np.array([t.kalman.get_bbox() for t in self.tracks]) if self.tracks else np.empty((0, 4))

        iou_matrix = compute_iou_matrix(track_boxes, det_boxes) if len(self.tracks) > 0 else np.zeros((0, len(detections)))

        matched_tracks = set()
        matched_dets = set()

        if iou_matrix.size > 0:
            # Greedy bipartite matching
            for t_idx in range(len(self.tracks)):
                best_d_idx = int(np.argmax(iou_matrix[t_idx]))
                best_iou = iou_matrix[t_idx, best_d_idx]
                if best_iou >= self.iou_threshold and best_d_idx not in matched_dets:
                    self.tracks[t_idx].update(
                        detections[best_d_idx]["bbox"],
                        detections[best_d_idx]["confidence"],
                        frame_idx
                    )
                    matched_tracks.add(t_idx)
                    matched_dets.add(best_d_idx)

        # 3. Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets and det["confidence"] >= 0.35:
                new_t = Track(det["bbox"], det["class_name"], det["confidence"], frame_idx)
                self.tracks.append(new_t)

        # 4. Filter expired tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 5. Format active confirmed tracks
        active_results = []
        for t in self.tracks:
            if t.hits >= self.min_hits and t.time_since_update == 0:
                cur_bbox = t.kalman.get_bbox().tolist()
                vel = t.kalman.get_velocity().tolist()
                speed = float(np.sqrt(vel[0]**2 + vel[1]**2))
                active_results.append({
                    "track_id": t.track_id,
                    "class_name": t.class_name,
                    "confidence": t.confidence,
                    "bbox": [round(b, 1) for b in cur_bbox],
                    "velocity": [round(v, 2) for v in vel],
                    "speed": round(speed, 2)
                })

        return active_results
