"""EC3D helpers: the safe unpickler, mirroring, the fault measures and the feedback sentences.
These tests build small fake data, so they run without the EC3D file."""
import io
import pickle

import numpy as np
import pytest

from src.ec3d import (CLASSES, L_ANKLE, L_HIP, L_KNEE, MID_HIP, NECK, R_ANKLE, R_HIP, R_KNEE, SafeUnpickler,
                      feedback, measures, mirror)


def test_safe_unpickler_loads_arrays_but_refuses_other_objects():
    good = pickle.dumps({"poses": np.zeros((2, 3))})
    assert SafeUnpickler(io.BytesIO(good)).load()["poses"].shape == (2, 3)
    bad = pickle.dumps(print)  # a pickle that would import a function when loaded
    with pytest.raises(pickle.UnpicklingError):
        SafeUnpickler(io.BytesIO(bad)).load()


def standing(stance=1.0):
    """(1, 19, 3) a straight standing person, feet `stance` x hip width apart; x = left-right, z = up."""
    p = np.zeros((1, 19, 3))
    p[0, NECK] = [0, 0, 1]
    p[0, MID_HIP] = [0, 0, 0]
    for hip, knee, ankle, side in [(R_HIP, R_KNEE, R_ANKLE, -1), (L_HIP, L_KNEE, L_ANKLE, 1)]:
        p[0, hip] = [0.2 * side, 0, 0]
        p[0, knee] = [0.1 * side * (1 + stance), 0, -0.5]  # halfway between hip and ankle: a straight leg
        p[0, ankle] = [0.2 * side * stance, 0, -1]
    return p


def test_mirror_swaps_sides_and_twice_is_identity():
    p = standing()
    p[0, R_KNEE, 1] = 0.3                           # mark the right knee
    m = mirror(p)
    assert m[0, L_KNEE, 1] == 0.3                   # it is now the left knee
    assert m[0, L_KNEE, 0] == -p[0, R_KNEE, 0]      # with x flipped
    assert np.allclose(mirror(m), p)


def test_measures_on_a_standing_person():
    m = measures(standing(stance=2.0))
    assert m["depth"] == pytest.approx(180, abs=1)  # straight knees
    assert m["stance"] == pytest.approx(2.0)        # ankles 2x hip width apart
    assert m["knees"] == pytest.approx(0.75)        # straight legs from hips 1x to ankles 2x: knees at 1.5 / 2


def test_every_label_has_a_feedback_sentence():
    m = {"depth": 95.0, "stance": 2.8, "knees": 0.6, "fold": 29.0}
    for label in CLASSES:
        assert len(feedback(label, m)) > 20
    assert "95 degrees" in feedback("not_low_enough", m)


def test_knees_inward_feedback_admits_when_the_measurement_disagrees():
    m = {"depth": 50.0, "stance": 1.7, "knees": 1.2, "fold": 0.0}
    assert "false alarm" in feedback("knees_inward", m)
    assert "false alarm" not in feedback("knees_inward", {**m, "knees": 0.6})
