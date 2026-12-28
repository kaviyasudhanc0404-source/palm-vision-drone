import numpy as np

from palm_angle.detector import Detection
from palm_angle.geometry import CameraModel
from palm_angle.hud import Hud, HudState, fmt_angle
from palm_angle.ripeness import Grade
from palm_angle.targeting import AngleHistory, BoxSmoother, TargetSelector

W, H = 1280, 720


def det(label, box, tid, conf=0.8):
    return Detection(0, label, conf, box, tid)


def test_class_priority_then_size():
    sel = TargetSelector((W, H))
    frond = det("frond", (500, 200, 900, 600), 1)
    trunk = det("trunk", (100, 100, 160, 300), 2)
    target, state = sel.update([frond, trunk], 0.0)
    assert target is trunk and state == "locked"


def test_target_is_kept_while_its_track_lives():
    sel = TargetSelector((W, H))
    a = det("trunk", (600, 300, 700, 600), 1)
    sel.update([a], 0.0)
    bigger = det("trunk", (200, 100, 600, 700), 2)
    target, _ = sel.update([bigger, det("trunk", (605, 300, 705, 600), 1)], 0.1)
    assert target.track_id == 1


def test_hold_then_switch():
    sel = TargetSelector((W, H), hold_seconds=1.0)
    sel.update([det("trunk", (600, 300, 700, 600), 1)], 0.0)
    other = det("frond", (100, 100, 300, 300), 5)
    target, state = sel.update([other], 0.5)
    assert state == "holding" and target.track_id == 1
    target, state = sel.update([other], 2.0)
    assert state == "locked" and target.track_id == 5


def test_searching_without_detections():
    target, state = TargetSelector((W, H)).update([], 0.0)
    assert target is None and state == "searching"


def test_box_smoother_reduces_jitter():
    sm = BoxSmoother(alpha=0.5)
    sm([det("trunk", (0, 0, 100, 100), 1)])
    out = sm([det("trunk", (10, 0, 110, 100), 1)])[0]
    assert out.box[0] == 5


def test_fmt_angle():
    assert fmt_angle(12.345) == "+12.3°"
    assert fmt_angle(-4) == "-4.0°"
    assert fmt_angle(None) == "--"


def test_hud_renders_landscape_and_portrait():
    for w, h in ((1920, 1080), (1080, 1920)):
        cam = CameraModel(w, h)
        img = np.full((h, w, 3), 90, np.uint8)
        d = det("trunk", (w * 0.4, h * 0.3, w * 0.6, h * 0.8), 3)
        history = AngleHistory()
        for t in np.linspace(0, 5, 20):
            history.add(t, 10 * np.sin(t), 5 * np.cos(t))
        v, hz = cam.angles(*d.point(), 20)
        state = HudState(
            5.0, 150, 20.0, "FIXED", [d, det("ffb", (10, 10, 80, 80), 4)], d, "locked", d.point(), v, hz, history
        )
        out = Hud(cam, brand="test").render(img.copy(), state)
        assert out.shape == img.shape
        assert (out != img).any()

        # with ripeness: graded bunch box and the counts card
        state.grades = [None, Grade("ripe", 0.93, 12)]
        state.bunch_counts = {"unripe": 1, "underripe": 0, "ripe": 3, "overripe": 0, "emptybunch": 2}
        hud = Hud(cam)
        graded = hud.render(img.copy(), state)
        assert hud.card is not None and graded.shape == img.shape
        assert (graded != out).any()

        # with weights: "~15 kg" on the bunch and a total-weight row (a taller card)
        card_without_weight = hud.card
        state.grades = [None, Grade("ripe", 0.93, 12, kg=15.0)]
        state.bunch_weight_kg = 186.0
        weighed = hud.render(img.copy(), state)
        assert hud.card[3] > card_without_weight[3] and (weighed != graded).any()

        # with size classes: a row of tiles under the weight (a taller card again)
        card_without_sizes = hud.card
        state.bunch_sizes = [("Small", 2, "5–10 kg"), ("Medium", 7, "10–15 kg"), ("Large", 3, "15–25 kg"),
                             ("Not sized", 1, "12.5 kg each")]  # fmt: skip
        sized = hud.render(img.copy(), state)
        assert hud.card[3] > card_without_sizes[3] and hud.card[3] < h and (sized != weighed).any()
