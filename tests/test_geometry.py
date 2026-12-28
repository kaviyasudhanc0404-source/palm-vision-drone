import math

import pytest

from palm_angle.geometry import CameraModel

CAM = CameraModel(1920, 1080, dfov_deg=82.0)


def test_field_of_view_matches_diagonal():
    diag = 2 * math.degrees(math.atan(math.hypot(CAM.width, CAM.height) / 2 / CAM.focal_px))
    assert diag == pytest.approx(82.0)
    assert CAM.hfov_deg > CAM.vfov_deg


@pytest.mark.parametrize("pitch", [-60, -20, 0, 15, 45, 80])
def test_image_centre_sees_the_camera_pitch(pitch):
    v, h = CAM.angles(CAM.cx, CAM.cy, pitch)
    assert v == pytest.approx(pitch)
    assert h == pytest.approx(0.0, abs=1e-9)


def test_level_camera_top_and_bottom_edges():
    top, _ = CAM.angles(CAM.cx, 0, 0)
    bottom, _ = CAM.angles(CAM.cx, CAM.height, 0)
    assert top == pytest.approx(CAM.vfov_deg / 2)
    assert bottom == pytest.approx(-CAM.vfov_deg / 2)


def test_signs_up_down_left_right():
    v_up, _ = CAM.angles(CAM.cx, 100, 0)
    v_down, _ = CAM.angles(CAM.cx, 1000, 0)
    _, h_left = CAM.angles(100, CAM.cy, 0)
    _, h_right = CAM.angles(1800, CAM.cy, 0)
    assert v_up > 0 > v_down
    assert h_right > 0 > h_left


def test_camera_tilted_up_sees_horizon_below_centre():
    row = CAM.horizon_row(30)
    assert row > CAM.cy
    v, _ = CAM.angles(CAM.cx, row, 30)
    assert v == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pitch,elev", [(0, 10), (25, 40), (-30, -45), (60, 70)])
def test_row_of_elevation_is_inverse_of_angles(pitch, elev):
    row = CAM.row_of_elevation(elev, pitch)
    v, _ = CAM.angles(CAM.cx, row, pitch)
    assert v == pytest.approx(elev)


def test_column_of_azimuth_is_inverse_for_level_camera():
    x = CAM.column_of_azimuth(12.5)
    _, h = CAM.angles(x, CAM.cy, 0)
    assert h == pytest.approx(12.5)


def test_resized_camera_keeps_angles():
    small = CAM.resized(960, 540)
    assert small.angles(100, 50, 20) == pytest.approx(CAM.angles(200, 100, 20))


def test_straight_up_is_ninety_degrees():
    v, _ = CAM.angles(CAM.cx, CAM.cy, 90)
    assert v == pytest.approx(90.0)
    assert CAM.row_of_elevation(0, 90) is None  # horizon behind the image plane
