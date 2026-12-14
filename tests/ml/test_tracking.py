from ml.tracking.tracker import ByteTracker

def test_bytetrack_association():
    tracker = ByteTracker(iou_threshold=0.3, max_age=5, min_hits=1)
    
    # Frame 1 detections
    dets_f1 = [
        {"class_name": "car", "confidence": 0.90, "bbox": [100.0, 100.0, 200.0, 200.0]},
        {"class_name": "car", "confidence": 0.85, "bbox": [400.0, 400.0, 500.0, 500.0]}
    ]
    tracks_f1 = tracker.update(dets_f1, frame_idx=0)
    assert len(tracks_f1) == 2
    id_1 = tracks_f1[0]["track_id"]
    id_2 = tracks_f1[1]["track_id"]
    assert id_1 != id_2
    
    # Frame 2 detections (slight movement)
    dets_f2 = [
        {"class_name": "car", "confidence": 0.92, "bbox": [105.0, 102.0, 205.0, 202.0]},
        {"class_name": "car", "confidence": 0.88, "bbox": [408.0, 405.0, 508.0, 505.0]}
    ]
    tracks_f2 = tracker.update(dets_f2, frame_idx=1)
    assert len(tracks_f2) == 2
    # Persistent IDs maintained
    assert tracks_f2[0]["track_id"] == id_1
    assert tracks_f2[1]["track_id"] == id_2
