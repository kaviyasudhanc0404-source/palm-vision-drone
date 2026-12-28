import numpy as np
import pytest

from palm_angle.crops import square_crop, square_window


def _inside(box, window):
    x0, y0, side = window
    return x0 <= box[0] and y0 <= box[1] and box[2] <= x0 + side and box[3] <= y0 + side


@pytest.mark.parametrize(
    "box",
    [(10, 20, 400, 380), (0, 0, 416, 416), (100, 100, 200, 180), (300, 50, 410, 150), (0, 300, 60, 416)],
)
def test_square_image_never_needs_fill(box):
    img = np.full((416, 416, 3), 200, np.uint8)
    crop, window, padded = square_crop(img, box, pad=0.10)
    assert crop.shape[0] == crop.shape[1] == window[2]
    assert not padded
    assert _inside(box, window)


def test_small_box_gets_context_and_stays_centred():
    x0, y0, side = square_window((500, 300, 600, 380), 1280, 720, pad=0.10)
    assert side == 120  # long side 100 + 10 % on each side
    assert (x0 + side / 2, y0 + side / 2) == (550, 340)


def test_window_is_shifted_inside_at_the_edge():
    box = (1200, 10, 1279, 90)
    x0, y0, side = square_window(box, 1280, 720, pad=0.10)
    assert x0 + side <= 1280 and y0 >= 0
    assert _inside(box, (x0, y0, side))


def test_box_longer_than_short_side_is_filled():
    img = np.zeros((720, 1280, 3), np.uint8)
    crop, (x0, y0, side), padded = square_crop(img, (100, 0, 1000, 719), pad=0.10, fill=114)
    assert padded and side == 900
    assert crop.shape == (900, 900, 3)
    assert crop[0, 450, 0] == 114  # grey above the image
