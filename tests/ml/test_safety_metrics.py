import math
from ml.safety_metrics.surrogate_metrics import (
    compute_distance,
    compute_closing_speed,
    compute_time_to_collision,
    compute_trajectory_intersection,
    compute_post_encroachment_time,
    evaluate_surrogate_risk_tier
)

def test_compute_distance():
    pos_a = (0.0, 0.0)
    pos_b = (3.0, 4.0)
    dist = compute_distance(pos_a, pos_b)
    assert math.isclose(dist, 5.0, rel_tol=1e-5)

def test_compute_closing_speed_approaching():
    pos_a = (0.0, 0.0)
    vel_a = (10.0, 0.0) # moving right towards B
    pos_b = (20.0, 0.0)
    vel_b = (0.0, 0.0) # stationary
    closing_speed = compute_closing_speed(pos_a, vel_a, pos_b, vel_b)
    assert math.isclose(closing_speed, 10.0, rel_tol=1e-5)

def test_compute_closing_speed_diverging():
    pos_a = (0.0, 0.0)
    vel_a = (-5.0, 0.0) # moving left, away from B
    pos_b = (20.0, 0.0)
    vel_b = (0.0, 0.0)
    closing_speed = compute_closing_speed(pos_a, vel_a, pos_b, vel_b)
    assert closing_speed < 0 # Moving apart

def test_compute_time_to_collision():
    # Head-on collision course: distance = 50m, relative closing speed = 25m/s -> TTC = 2.0s
    pos_a = (0.0, 0.0)
    vel_a = (15.0, 0.0)
    pos_b = (50.0, 0.0)
    vel_b = (-10.0, 0.0)
    ttc = compute_time_to_collision(pos_a, vel_a, pos_b, vel_b)
    assert ttc is not None
    assert math.isclose(ttc, 2.0, rel_tol=1e-5)

def test_compute_time_to_collision_diverging_is_none():
    pos_a = (0.0, 0.0)
    vel_a = (-10.0, 0.0)
    pos_b = (50.0, 0.0)
    vel_b = (10.0, 0.0)
    ttc = compute_time_to_collision(pos_a, vel_a, pos_b, vel_b)
    assert ttc is None # No collision expected

def test_compute_post_encroachment_time():
    # Car A leaves intersection at t=4.0s, Car B enters intersection at t=6.5s -> PET = 2.5s
    pet = compute_post_encroachment_time(entry_time_a=2.0, exit_time_a=4.0, entry_time_b=6.5)
    assert math.isclose(pet, 2.5, rel_tol=1e-5)

def test_evaluate_surrogate_risk_tier():
    # Critical risk: TTC = 1.2s (< 1.5s)
    res_critical = evaluate_surrogate_risk_tier(ttc=1.2)
    assert res_critical["tier"] == "CRITICAL"
    assert res_critical["alert"] is True

    # Low risk: TTC = 5.0s
    res_low = evaluate_surrogate_risk_tier(ttc=5.0)
    assert res_low["tier"] == "LOW"
    assert res_low["alert"] is False
