from palm_angle.analyzer import PROJECT_ROOT, _portable_paths


def test_project_paths_become_relative():
    summary = {
        "model": str(PROJECT_ROOT / "RUNS" / "palm_yolo26_run" / "weights" / "best.pt"),
        "outputs": {"video": str(PROJECT_ROOT / "outputs" / "clip" / "clip_angles.mp4")},
        "settings": {"out_dir": str(PROJECT_ROOT / "outputs"), "stride": 2},
    }
    out = _portable_paths(summary)
    assert out["model"] == "RUNS/palm_yolo26_run/weights/best.pt"
    assert out["outputs"]["video"] == "outputs/clip/clip_angles.mp4"
    assert out["settings"] == {"out_dir": "outputs", "stride": 2}


def test_other_values_are_kept():
    outside = str(PROJECT_ROOT.parent / "elsewhere" / "video.mp4")
    data = {"source": "videos/clip.mp4", "webcam": "0", "grade": "ripe", "list": [outside, 1.5, None]}
    assert _portable_paths(data) == data
