from types import SimpleNamespace

import numpy as np
import pytest

from palm_angle.detector import Detection
from palm_angle.ripeness import RipenessGrader, grade_name

NAMES = ["emptybunch", "overripe", "ripe", "underripe", "unripe"]  # Ultralytics sorts class folders


class FakeClassifier:
    """Stands in for a YOLO26-cls model: returns the queued probabilities, one per crop."""

    task = "classify"
    names = dict(enumerate(NAMES))

    def __init__(self):
        self.queue = []

    def predict(self, crops, **kwargs):
        return [SimpleNamespace(probs=SimpleNamespace(data=_Tensor(self.queue.pop(0)))) for _ in crops]


class _Tensor:
    def __init__(self, values):
        self.values = np.array(values, float)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def one_hot(grade, p=0.9):
    probs = np.full(len(NAMES), (1 - p) / (len(NAMES) - 1))
    probs[NAMES.index(grade)] = p
    return probs


def ffb(tid, box=(100, 100, 200, 220)):
    return Detection(1, "ffb", 0.8, box, tid)


FRAME = np.zeros((480, 640, 3), np.uint8)


@pytest.fixture
def grader():
    return RipenessGrader(FakeClassifier(), min_frames=3)


def test_grades_are_shown_least_to_most_ripe(grader):
    assert grader.order == ["unripe", "underripe", "ripe", "overripe", "emptybunch"]
    assert grade_name("emptybunch") == "Empty bunch" and grade_name("ripe") == "Ripe"


def test_track_grade_is_the_mean_over_its_frames(grader):
    for t, grade in enumerate(["ripe", "ripe", "underripe"]):
        grader.model.queue.append(one_hot(grade))
        (g,) = grader.update(FRAME, [ffb(7)], t)
    assert g.name == "ripe" and g.frames == 3
    (row,) = grader.bunch_rows()
    assert row["track_id"] == 7 and row["agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert grader.counts()["ripe"] == 1


def test_bunch_is_counted_only_after_min_frames(grader):
    for t in range(2):
        grader.model.queue.append(one_hot("unripe"))
        grader.update(FRAME, [ffb(1)], t)
    assert sum(grader.counts().values()) == 0
    grader.model.queue.append(one_hot("unripe"))
    grader.update(FRAME, [ffb(1)], 2)
    assert grader.counts()["unripe"] == 1


def test_only_large_enough_bunches_are_graded(grader):
    grader.model.queue.append(one_hot("overripe"))
    trunk = Detection(0, "trunk", 0.9, (0, 0, 300, 400), 2)
    tiny = ffb(3, (10, 10, 20, 20))
    untracked = ffb(None)
    grades = grader.update(FRAME, [trunk, tiny, untracked])
    assert grades[0] is None and grades[1] is None
    assert grades[2].name == "overripe" and grades[2].frames == 1
    assert grader.bunch_rows() == []  # untracked boxes are never counted
    assert grader.tally(grades)["overripe"] == 1


def test_rejects_a_detection_model():
    model = FakeClassifier()
    model.task = "detect"
    with pytest.raises(ValueError):
        RipenessGrader(model)
