import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
import math
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from collections import defaultdict
from ml.safety_metrics.surrogate_metrics import (
    compute_distance,
    compute_closing_speed,
    compute_time_to_collision,
    evaluate_surrogate_risk_tier
)

class SpatiotemporalFeatureExtractor:
    """
    Extracts 18-dimensional kinematic and surrogate safety feature vectors per frame.
    Features:
    [0] norm_cx, [1] norm_cy, [2] vx, [3] vy, [4] speed, [5] ax, [6] ay,
    [7] heading, [8] min_dist, [9] closing_speed, [10] min_ttc, [11] pet,
    [12] delta_heading, [13] norm_w, [14] norm_h, [15] actor_count,
    [16] overlap_ratio, [17] heuristic_risk
    """
    FEATURE_DIM = 18

    def __init__(self, frame_width: float = 1280.0, frame_height: float = 720.0, max_ttc_cap: float = 10.0):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_ttc_cap = max_ttc_cap

    def extract_from_tracks(self, tracks_data: List[Dict[str, Any]], video_name: str = "") -> pd.DataFrame:
        """
        Ingests flat tracking instances and computes full 18-dim feature dataframe.
        """
        if not tracks_data:
            return pd.DataFrame(columns=[
                "video_name", "frame_index", "track_id", "class_name"
            ] + [f"f_{i}" for i in range(self.FEATURE_DIM)])

        # Group by frame index
        frames_dict = defaultdict(list)
        for t in tracks_data:
            frames_dict[t["frame_index"]].append(t)

        rows = []
        # Maintain past velocity for acceleration calculation: track_id -> [prev_vx, prev_vy]
        prev_velocities = {}

        sorted_frame_indices = sorted(frames_dict.keys())
        for f_idx in sorted_frame_indices:
            actors = frames_dict[f_idx]
            actor_count = len(actors)

            for i, actor in enumerate(actors):
                tid = actor["track_id"]
                bbox = actor["bbox"] # [x1, y1, x2, y2]
                w = max(1.0, bbox[2] - bbox[0])
                h = max(1.0, bbox[3] - bbox[1])
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                norm_cx = cx / self.frame_width
                norm_cy = cy / self.frame_height
                norm_w = w / self.frame_width
                norm_h = h / self.frame_height

                vx, vy = actor.get("velocity", [0.0, 0.0])
                speed = float(np.sqrt(vx**2 + vy**2))
                heading = float(math.atan2(vy, vx)) if speed > 0.1 else 0.0

                # Acceleration
                if tid in prev_velocities:
                    pvx, pvy = prev_velocities[tid]
                    ax = vx - pvx
                    ay = vy - pvy
                else:
                    ax, ay = 0.0, 0.0
                prev_velocities[tid] = [vx, vy]

                # Pairwise interactions with other actors in the frame
                min_dist = 999.0
                closest_closing_speed = 0.0
                min_ttc = self.max_ttc_cap
                pet_estimate = self.max_ttc_cap
                delta_heading = 0.0
                overlap_ratio = 0.0

                pos_a = (cx, cy)
                vel_a = (vx, vy)

                for j, other in enumerate(actors):
                    if i == j:
                        continue
                    o_bbox = other["bbox"]
                    o_cx = (o_bbox[0] + o_bbox[2]) / 2.0
                    o_cy = (o_bbox[1] + o_bbox[3]) / 2.0
                    o_vx, o_vy = other.get("velocity", [0.0, 0.0])

                    dist = compute_distance(pos_a, (o_cx, o_cy))
                    closing_speed = compute_closing_speed(pos_a, vel_a, (o_cx, o_cy), (o_vx, o_vy))

                    if dist < min_dist:
                        min_dist = dist
                        closest_closing_speed = closing_speed
                        o_speed = float(np.sqrt(o_vx**2 + o_vy**2))
                        o_heading = float(math.atan2(o_vy, o_vx)) if o_speed > 0.1 else 0.0
                        delta_heading = abs(heading - o_heading)

                    # Compute physical TTC
                    ttc_val = compute_time_to_collision(pos_a, vel_a, (o_cx, o_cy), (o_vx, o_vy), min_closing_speed=0.2)
                    if ttc_val is not None and ttc_val < min_ttc:
                        min_ttc = ttc_val

                # Evaluate surrogate heuristic risk tier
                surrogate_eval = evaluate_surrogate_risk_tier(
                    ttc=min_ttc if min_ttc < self.max_ttc_cap else None,
                    closing_speed=closest_closing_speed
                )
                heuristic_risk = surrogate_eval["risk_score"]

                feature_vec = [
                    round(norm_cx, 4),
                    round(norm_cy, 4),
                    round(vx, 3),
                    round(vy, 3),
                    round(speed, 3),
                    round(ax, 3),
                    round(ay, 3),
                    round(heading, 3),
                    round(min_dist / 100.0, 3), # Scaled
                    round(closest_closing_speed, 3),
                    round(min_ttc, 3),
                    round(pet_estimate, 3),
                    round(delta_heading, 3),
                    round(norm_w, 4),
                    round(norm_h, 4),
                    float(actor_count),
                    round(overlap_ratio, 3),
                    round(heuristic_risk, 3)
                ]

                row_dict = {
                    "video_name": video_name,
                    "frame_index": f_idx,
                    "track_id": tid,
                    "class_name": actor.get("class_name", "car"),
                    "min_ttc": round(min_ttc, 3),
                    "heuristic_risk": round(heuristic_risk, 3)
                }
                for dim_idx, val in enumerate(feature_vec):
                    row_dict[f"feat_{dim_idx}"] = val

                rows.append(row_dict)

        return pd.DataFrame(rows)
