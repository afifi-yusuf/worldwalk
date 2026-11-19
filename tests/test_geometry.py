import numpy as np

from worldwalk.geometry import (
    dir_from_yaw_pitch,
    perspective_dirs,
    rot_x,
    rot_y,
    rotation_between,
    sample_equirect,
    wrap_deg,
    yaw_pitch_from_dir,
)


def test_yaw_pitch_round_trip():
    yaw = np.array([-179.0, -90, -10, 0, 33, 90, 179.5])
    pitch = np.array([-89.0, -45, -5, 0, 12, 60, 89])
    y2, p2 = yaw_pitch_from_dir(dir_from_yaw_pitch(yaw, pitch))
    assert np.allclose(wrap_deg(y2 - yaw), 0, atol=1e-9)
    assert np.allclose(p2, pitch, atol=1e-9)


def test_conventions():
    # yaw +90 points right (+x); pitch +90 points up (+y).
    assert np.allclose(dir_from_yaw_pitch(90, 0), [1, 0, 0], atol=1e-12)
    assert np.allclose(dir_from_yaw_pitch(0, 90), [0, 1, 0], atol=1e-12)
    assert np.allclose(rot_y(90) @ [0, 0, 1], [1, 0, 0], atol=1e-12)
    assert np.allclose(rot_x(90) @ [0, 0, 1], [0, 1, 0], atol=1e-12)


def test_perspective_centre_ray():
    d = perspective_dirs(9, 9, 90, yaw_deg=30, pitch_deg=10)
    y, p = yaw_pitch_from_dir(d[4, 4])
    assert abs(y - 30) < 1e-9 and abs(p - 10) < 1e-9
    # Left edge of a 90 degree view is 45 degrees left of centre (at pitch 0).
    d0 = perspective_dirs(1000, 2, 90)
    y_left, _ = yaw_pitch_from_dir(d0[0, 0])
    assert abs(y_left + 45) < 0.2


def test_rotation_between():
    a = np.array([0.1, 0.98, -0.05])
    a /= np.linalg.norm(a)
    r = rotation_between(a, np.array([0, 1.0, 0]))
    assert np.allclose(r @ a, [0, 1, 0], atol=1e-9)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)


def test_sampling_wraps_horizontally():
    # A periodic image sampled just either side of the u=0/1 seam must agree;
    # without wrap handling the right edge would interpolate towards black.
    w, h = 64, 32
    col = 127.5 + 127.5 * np.sin(2 * np.pi * (np.arange(w) + 0.5) / w)
    img = np.tile(col.astype(np.float32), (h, 1))[..., None].repeat(3, -1)
    a = sample_equirect(img, np.array([[179.9]]), np.array([[0.0]]))
    b = sample_equirect(img, np.array([[-179.9]]), np.array([[0.0]]))
    expected = 127.5 + 127.5 * np.sin(2 * np.pi * 0.0)  # value at the seam
    assert abs(float(a[0, 0, 0]) - float(b[0, 0, 0])) < 1.0
    assert abs(float(a[0, 0, 0]) - expected) < 8.0
