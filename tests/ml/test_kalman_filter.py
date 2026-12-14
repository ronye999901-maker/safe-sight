import numpy as np
from ml.tracking.kalman_filter import KalmanBoxTracker

def test_kalman_filter_initialization_and_prediction():
    bbox = [100.0, 100.0, 200.0, 200.0]
    tracker = KalmanBoxTracker(bbox)
    
    pred_bbox = tracker.predict()
    assert len(pred_bbox) == 4
    # Centroid should remain approximately stable initially
    assert np.isclose(pred_bbox[0] + (pred_bbox[2]-pred_bbox[0])/2, 150.0, atol=2.0)

def test_kalman_filter_velocity_estimation():
    bbox1 = [100.0, 100.0, 200.0, 200.0]
    tracker = KalmanBoxTracker(bbox1)
    
    # Simulate moving 10 pixels right each frame
    for step in range(1, 6):
        tracker.predict()
        bbox_next = [100.0 + step * 10, 100.0, 200.0 + step * 10, 200.0]
        tracker.update(np.array(bbox_next))
        
    vel = tracker.get_velocity()
    assert vel[0] > 5.0 # Positive x-velocity detected
