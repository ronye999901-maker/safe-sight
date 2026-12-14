import numpy as np

class KalmanBoxTracker:
    """
    8-Dimensional State Kalman Filter for bounding box tracking:
    State: [x_center, y_center, aspect_ratio, height, vx, vy, va, vh]
    Measurement: [x_center, y_center, aspect_ratio, height]
    """
    def __init__(self, bbox):
        # State transition matrix F (8x8)
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0 # pos += vel

        # Measurement matrix H (4x8)
        self.H = np.eye(4, 8)

        # Measurement covariance R (4x4)
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])

        # Process covariance Q (8x8)
        self.Q = np.eye(8)
        self.Q[4:, 4:] *= 0.01

        # Error covariance P (8x8)
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 1000.0

        # Initialize state with bbox: [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox
        w = max(1e-2, x2 - x1)
        h = max(1e-2, y2 - y1)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        aspect = w / h
        self.x = np.array([cx, cy, aspect, h, 0, 0, 0, 0], dtype=float)

    def predict(self) -> np.ndarray:
        """Predict next state vector"""
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.get_bbox()

    def update(self, bbox: np.ndarray):
        """Update state with observed measurement bbox [x1, y1, x2, y2]"""
        x1, y1, x2, y2 = bbox
        w = max(1e-2, x2 - x1)
        h = max(1e-2, y2 - y1)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        aspect = w / h
        z = np.array([cx, cy, aspect, h], dtype=float)

        y = z - np.dot(self.H, self.x) # Innovation
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S)) # Kalman Gain

        self.x = self.x + np.dot(K, y)
        self.P = self.P - np.dot(np.dot(K, self.H), self.P)

    def get_bbox(self) -> np.ndarray:
        """Convert state [cx, cy, aspect, h] back to [x1, y1, x2, y2]"""
        cx, cy, aspect, h = self.x[:4]
        w = aspect * h
        return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])

    def get_velocity(self) -> np.ndarray:
        """Return instantaneous velocity vector [vx, vy]"""
        return self.x[4:6]
