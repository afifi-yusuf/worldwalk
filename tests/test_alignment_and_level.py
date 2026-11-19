import numpy as np
import pytest

from worldwalk.geometry import rot_x, rot_z, rotate_equirect
from worldwalk.level import estimate_level
from worldwalk.sources.synthetic import generate, transformed_copy
from worldwalk.transitions import estimate_alignment


@pytest.fixture(scope="module")
def city():
    return generate("city", seed=3, width=1024)


@pytest.mark.parametrize("dyaw,dpitch,zoom", [(0, 0, 1.0), (6, 0, 1.0), (0, 4, 1.0), (-5, -3, 1.1), (10, -5, 1.15)])
def test_alignment_recovers_known_similarity(city, dyaw, dpitch, zoom):
    b = transformed_copy(city, dyaw, dpitch, zoom, center_yaw=40.0)
    est_yaw, est_pitch, est_scale, ncc_id, ncc_best = estimate_alignment(city, None, 40.0, b, None, 40.0)
    assert abs(est_yaw - dyaw) <= 1.0
    assert abs(est_pitch - dpitch) <= 1.0
    assert abs(est_scale - zoom) <= 0.06
    assert ncc_best >= ncc_id


def test_level_recovers_tilt(city):
    # Tilt a levelled city scene by a known rotation; levelling should undo it.
    tilt = rot_z(4.0) @ rot_x(-3.0)
    tilted = rotate_equirect(city, tilt)
    r, info = estimate_level(tilted)
    assert r is not None, info
    expected = np.degrees(np.arccos((tilt @ [0, 1, 0])[1]))
    assert abs(info["tilt_deg"] - expected) < 1.0
