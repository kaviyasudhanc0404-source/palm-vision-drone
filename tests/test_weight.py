import pytest

from palm_angle.detector import Detection
from palm_angle.ripeness import RipenessGrader
from palm_angle.weight import NOT_SIZED, WeightScale, size_class, size_ratio
from tests.test_ripeness import FRAME, FakeClassifier, one_hot

SIZE = (640, 480)  # frame (width, height)
TRUNK = (250, 200, 450, 420)  # 200 px wide, 220 px tall


def bunch(ratio, x0=320, y0=100, tid=1):
    width = ratio * 200  # bunch width for this size ratio against TRUNK
    return Detection(1, "ffb", 0.8, (x0, y0, x0 + width, y0 + 60), tid)


def trunk(box=TRUNK, tid=99):
    return Detection(0, "trunk", 0.9, box, tid)


# --- scale ---


def test_scale_maps_the_ratio_into_the_size_classes():
    s = WeightScale()
    assert s.kg(0.12) == 5 and s.kg(0.20) == 10 and s.kg(0.30) == 15 and s.kg(0.45) == 25
    assert s.kg(0.25) == pytest.approx(12.5)  # linear in between
    assert s.kg(0.01) == 5 and s.kg(2.0) == 25  # clamped at both ends
    assert s.kg(None) == s.default_kg
    assert [size_class(kg) for kg in (5, 9.9, 10, 14.9, 15, 25)] == [
        "Small", "Small", "Medium", "Medium", "Large", "Large",
    ]  # fmt: skip


def test_scale_from_text_and_bad_scales():
    s = WeightScale.parse("0.1:4, 0.5:30", default_kg=11)
    assert s.ratios == (0.1, 0.5) and s.weights == (4, 30) and s.default_kg == 11
    for bad in ("0.3:15,0.2:10", "0.2:10", "0.2-10,0.3:15", "0.2:10,0.3:0"):
        with pytest.raises(ValueError):
            WeightScale.parse(bad)


def test_size_ranges_follow_the_scale():
    assert WeightScale().size_ranges() == {
        "Small": "5–10 kg", "Medium": "10–15 kg", "Large": "15–25 kg", NOT_SIZED: "12.5 kg each",
    }  # fmt: skip


# --- size ratio ---


def test_ratio_is_bunch_width_over_the_nearest_trunk_width():
    assert size_ratio(bunch(0.3).box, [TRUNK], SIZE) == pytest.approx(0.3)
    # the same scene twice as close: the ratio does not change
    near = size_ratio((40, 40, 100, 160), [(20, 40, 220, 470)], (1280, 960))
    assert near == pytest.approx(0.3)


def test_the_closest_trunk_is_used():
    far = (520, 200, 620, 420)
    wide = (100, 200, 400, 420)  # 300 px, its right edge is 30 px from the bunch centre
    assert size_ratio(bunch(0.3, x0=400).box, [far, wide], SIZE) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "box, trunks",
    [
        ((0, 100, 40, 160), [TRUNK]),  # bunch cut by the frame edge
        ((320, 100, 350, 160), []),  # no trunk at all
        ((520, 100, 550, 160), [(250, 200, 350, 420)]),  # trunk too far away (another tree)
        ((320, 100, 350, 160), [(0, 200, 400, 420)]),  # trunk cut by the frame edge
        ((320, 100, 350, 160), [(300, 10, 400, 470)]),  # trunk filling the frame height (seen from its foot)
    ],
)
def test_no_ratio_without_a_trustworthy_trunk(box, trunks):
    assert size_ratio(box, trunks, SIZE) is None


# --- grader with weights ---


@pytest.fixture
def grader():
    return RipenessGrader(FakeClassifier(), min_frames=3, weight_scale=WeightScale())


def run(grader, frames):
    """frames: list of (grade, detections); returns the grades of the last frame."""
    for t, (grade, dets) in enumerate(frames):
        grader.model.queue.extend(one_hot(grade) for d in dets if d.label == "ffb")
        out = grader.update(FRAME, dets, float(t))
    return out


def test_track_weight_uses_the_median_size(grader):
    # 0.3, 0.3, 0.15 (a frond hides half the bunch) -> median 0.3 -> 15 kg
    grades = run(grader, [("ripe", [bunch(w), trunk()]) for w in (0.3, 0.3, 0.15)])
    assert grades[0].kg == pytest.approx(15)
    (row,) = grader.bunch_rows()
    assert row["size_ratio"] == 0.3 and row["size_frames"] == 3 and row["size_source"] == "trunk"
    assert row["size_class"] == "Large" and row["est_weight_kg"] == 15
    assert grader.weights()["ripe"] == 15


def test_total_adds_every_counted_bunch_once(grader):
    frames = [("unripe", [bunch(0.2, tid=1), bunch(0.3, x0=330, tid=2), trunk()]) for _ in range(5)]
    run(grader, frames)
    assert sum(grader.weights().values()) == pytest.approx(10 + 15)  # 5 frames each, still counted once
    assert grader.counts()["unripe"] == 2


def test_bunch_without_trunk_gets_the_default_weight(grader):
    run(grader, [("ripe", [bunch(0.3)]) for _ in range(3)])
    (row,) = grader.bunch_rows()
    assert row["size_source"] == "default (no trunk)" and row["est_weight_kg"] == WeightScale().default_kg
    assert row["size_class"] == NOT_SIZED  # not called Medium: it was never measured


def test_bunches_are_counted_per_size_class(grader):
    sized = [bunch(0.15, tid=1), bunch(0.25, x0=330, tid=2), bunch(0.4, x0=340, tid=3), trunk()]
    run(grader, [("ripe", sized) for _ in range(3)])
    run(grader, [("ripe", [bunch(0.3, tid=4)]) for _ in range(3)])  # no trunk in view
    run(grader, [("emptybunch", [bunch(0.3, tid=5), trunk()]) for _ in range(3)])  # not weighed
    assert grader.size_counts() == {"Small": 1, "Medium": 1, "Large": 1, NOT_SIZED: 1}


def test_empty_bunches_are_not_weighed(grader):
    run(grader, [("emptybunch", [bunch(0.3), trunk()]) for _ in range(3)])
    (row,) = grader.bunch_rows()
    assert row["est_weight_kg"] is None and row["size_class"] is None
    assert sum(grader.weights().values()) == 0 and grader.counts()["emptybunch"] == 1


def test_bunches_not_yet_counted_add_no_weight(grader):
    run(grader, [("ripe", [bunch(0.3), trunk()]) for _ in range(2)])
    assert sum(grader.weights().values()) == 0


def test_untracked_bunch_is_weighed_from_its_own_frame(grader):
    grades = run(grader, [("overripe", [bunch(0.45, tid=None), trunk()])])
    assert grades[0].kg == pytest.approx(25)
    assert grader.tally_weights(grades)["overripe"] == pytest.approx(25)
    assert grader.tally_sizes(grades)["Large"] == 1


def test_no_scale_no_weights():
    g = RipenessGrader(FakeClassifier())
    g.model.queue.append(one_hot("ripe"))
    (grade,) = g.update(FRAME, [bunch(0.3)])
    assert (
        grade.kg is None
        and g.weights() is None
        and g.size_counts() is None
        and "est_weight_kg" not in (g.bunch_rows() or [{}])[0]
    )
