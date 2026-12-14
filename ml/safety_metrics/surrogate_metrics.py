import math
from typing import Tuple, Optional, Dict, Any

def compute_distance(pos_a: Tuple[float, float], pos_b: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance (in meters or normalized units) between two actors.
    pos_a, pos_b: (x, y) coordinates
    """
    dx = pos_b[0] - pos_a[0]
    dy = pos_b[1] - pos_a[1]
    return math.sqrt(dx * dx + dy * dy)

def compute_relative_velocity(vel_a: Tuple[float, float], vel_b: Tuple[float, float]) -> Tuple[float, float]:
    """
    Calculate relative velocity vector (v_b - v_a).
    vel_a, vel_b: (vx, vy) velocity components
    """
    return (vel_b[0] - vel_a[0], vel_b[1] - vel_a[1])

def compute_closing_speed(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float]
) -> float:
    """
    Calculate the closing speed between actor A and actor B along the line of sight.
    Positive value indicates closing distance (approaching each other).
    Negative value indicates opening distance (moving apart).
    """
    # Displacement vector from A to B
    dx = pos_b[0] - pos_a[0]
    dy = pos_b[1] - pos_a[1]
    dist = math.sqrt(dx * dx + dy * dy)
    
    if dist < 1e-5:
        return 0.0
    
    # Unit vector from A to B
    ux = dx / dist
    uy = dy / dist
    
    # Relative velocity (v_a - v_b projected on line of sight towards B)
    # v_closing = (v_a - v_b) . u_AB
    rel_vx = vel_a[0] - vel_b[0]
    rel_vy = vel_a[1] - vel_b[1]
    closing_speed = rel_vx * ux + rel_vy * uy
    
    return float(closing_speed)

def compute_time_to_collision(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float],
    min_closing_speed: float = 0.5
) -> Optional[float]:
    """
    Compute standard Time-to-Collision (TTC) in seconds.
    TTC = distance / closing_speed (when closing_speed > min_closing_speed).
    
    Returns:
        float: TTC in seconds if vehicles are on a closing collision trajectory.
        None: If vehicles are diverging or stationary (no collision path).
    """
    dist = compute_distance(pos_a, pos_b)
    closing_speed = compute_closing_speed(pos_a, vel_a, pos_b, vel_b)
    
    if closing_speed <= min_closing_speed:
        return None  # Moving away or stationary relative to each other
    
    ttc = dist / closing_speed
    return float(ttc)

def compute_trajectory_intersection(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float]
) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute linear trajectory intersection point and arrival times (t_a, t_b).
    Lines: P_A(t) = pos_a + t * vel_a
           P_B(s) = pos_b + s * vel_b
    
    Returns:
        (ix, iy, t_a, t_b) if valid forward intersection exists (t_a > 0 and t_b > 0).
        None if parallel or past intersection.
    """
    # Cross product determinant
    det = vel_a[0] * (-vel_b[1]) - vel_a[1] * (-vel_b[0])
    if abs(det) < 1e-6:
        return None # Parallel trajectories
    
    dp_x = pos_b[0] - pos_a[0]
    dp_y = pos_b[1] - pos_a[1]
    
    t_a = (dp_x * (-vel_b[1]) - dp_y * (-vel_b[0])) / det
    t_b = (vel_a[0] * dp_y - vel_a[1] * dp_x) / det
    
    if t_a < 0 or t_b < 0:
        return None # Intersection in the past
    
    ix = pos_a[0] + t_a * vel_a[0]
    iy = pos_a[1] + t_a * vel_a[1]
    
    return (ix, iy, float(t_a), float(t_b))

def compute_post_encroachment_time(
    entry_time_a: float,
    exit_time_a: float,
    entry_time_b: float
) -> Optional[float]:
    """
    Compute Post-Encroachment Time (PET).
    PET is the time elapsed between vehicle A leaving the conflict zone
    and vehicle B entering the same conflict zone: PET = entry_time_b - exit_time_a.
    """
    if entry_time_b < exit_time_a:
        # Overlapping occupancy (direct conflict / collision)
        return 0.0
    return float(entry_time_b - exit_time_a)

def evaluate_surrogate_risk_tier(
    ttc: Optional[float],
    pet: Optional[float] = None,
    closing_speed: float = 0.0
) -> Dict[str, Any]:
    """
    Classify surrogate safety values into actionable risk tiers and numeric probability.
    """
    if ttc is not None and ttc <= 1.5:
        return {
            "tier": "CRITICAL",
            "risk_score": round(min(1.0, 0.85 + (1.5 - ttc) * 0.1), 3),
            "alert": True,
            "reason": f"Critical TTC of {ttc:.2f}s (< 1.5s threshold)"
        }
    elif ttc is not None and ttc <= 2.5:
        return {
            "tier": "HIGH",
            "risk_score": round(0.60 + (2.5 - ttc) * 0.24, 3),
            "alert": True,
            "reason": f"High collision risk with TTC of {ttc:.2f}s"
        }
    elif ttc is not None and ttc <= 4.0:
        return {
            "tier": "MEDIUM",
            "risk_score": round(0.35 + (4.0 - ttc) * 0.16, 3),
            "alert": False,
            "reason": f"Moderate traffic approach, TTC {ttc:.2f}s"
        }
    elif pet is not None and pet <= 1.5:
        return {
            "tier": "HIGH",
            "risk_score": 0.72,
            "alert": True,
            "reason": f"Low Post-Encroachment Time of {pet:.2f}s"
        }
    else:
        return {
            "tier": "LOW",
            "risk_score": 0.08,
            "alert": False,
            "reason": "Normal kinematic trajectory"
        }
