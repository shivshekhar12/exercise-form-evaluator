"""Tests for the Qualcomm label rules and the hand-made form measures (no data needed)."""
import numpy as np

from src.qevd_form import measures
from src.qevd_labels import parse


def test_parse_finds_exercise_variant_and_tags():
    labels = ["pushups (on knees) - shallow", "pushups (on knees) - very wide", "jumping jacks - fast"]
    assert parse(labels) == ("push_up", "on_knees", {"shallow", "very wide"})
    assert parse(["squats - no obvious issue"]) == ("squat", "regular", {"no obvious issue"})
    assert parse(["jumping jacks - fast"]) is None                    # not one of our exercises


def standing_skeleton(F=40, hand_spread=1.0, feet_spread=1.0, sway=0.0, squat_depth=0.0):
    """A stick figure in image coordinates (y points down): shoulders 0.4 apart, hips 0.3 apart, torso 1.0 long."""
    xyz = np.zeros((F, 33, 3))
    t = np.linspace(0, 2 * np.pi, F)
    dx = sway * np.sin(t)                                           # sideways wobble
    dy = squat_depth * (1 - np.cos(t)) / 2                          # hips and shoulders go down and up once
    for left, right, half_width, y in [(11, 12, 0.2, 0.0), (23, 24, 0.15, 1.0)]:   # shoulders, hips
        xyz[:, left, 0], xyz[:, right, 0] = -half_width + dx, half_width + dx
        xyz[:, left, 1] = xyz[:, right, 1] = y + dy
    xyz[:, 15, 0], xyz[:, 16, 0] = -0.2 * hand_spread + dx, 0.2 * hand_spread + dx        # wrists
    xyz[:, 15, 1] = xyz[:, 16, 1] = 0.5 + dy
    xyz[:, 27, 0], xyz[:, 28, 0] = -0.15 * feet_spread, 0.15 * feet_spread                # ankles
    xyz[:, 27, 1] = xyz[:, 28, 1] = 2.0
    return xyz


def test_width_measures_follow_hand_and_feet_spread():
    base = measures(standing_skeleton())
    assert np.isclose(base["hand_width"], 1.0)                       # wrists exactly shoulder width apart
    assert np.isclose(base["feet_width"], 1.0)                       # ankles exactly hip width apart
    assert measures(standing_skeleton(hand_spread=1.8))["hand_width"] > 1.7
    assert measures(standing_skeleton(feet_spread=0.5))["feet_width"] < 0.6


def test_depth_and_sway_measures():
    still = measures(standing_skeleton())
    assert still["hip_drop"] < 1e-6 and still["sway"] < 1e-6
    deep = measures(standing_skeleton(squat_depth=0.5))
    assert 0.4 < deep["hip_drop"] < 0.55                             # hips travel ~0.5 torso lengths
    assert measures(standing_skeleton(sway=0.2))["sway"] > 0.2       # wobble of 0.2 / shoulder width 0.4
