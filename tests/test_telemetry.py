import pytest

from palm_angle.telemetry import PitchSource, find_sidecar_srt, load_pitch_source, read_csv, read_srt

SRT = """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
[iso: 100] [shutter: 1/500.0] [fnum: 2.8] [latitude: 3.1412] [longitude: 101.6865] [rel_alt: 12.3 abs_alt: 45.6]
[gb_yaw: 12.0 gb_pitch: -10.0 gb_roll: 0.0] </font>

2
00:00:01,000 --> 00:00:01,033
<font size="28">FrameCnt: 31, DiffTime: 33ms
[gb_yaw: 12.0 gb_pitch: 20.0 gb_roll: 0.0] </font>
"""


def test_fixed_source():
    src = PitchSource.fixed(12.5)
    assert src.is_fixed
    assert src.at(0) == src.at(100) == 12.5


def test_read_srt_and_interpolate(tmp_path):
    p = tmp_path / "DJI_0001.SRT"
    p.write_text(SRT, encoding="utf-8")
    src = read_srt(p)
    assert src.label == "SRT"
    assert src.at(0.0) == pytest.approx(-10.0)
    assert src.at(0.5) == pytest.approx(5.0)
    assert src.at(5.0) == pytest.approx(20.0)  # clamped after the last sample


def test_srt_without_pitch_is_rejected(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_srt(p)


def test_read_csv_detects_columns_and_milliseconds(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("time(millisecond),gimbal.pitch,gimbal.yaw\n1000,0,5\n3000,40,5\n", encoding="utf-8")
    src = read_csv(p, time_offset_s=1.0)
    assert src.at(0.0) == pytest.approx(0.0)
    assert src.at(1.0) == pytest.approx(20.0)


def test_sidecar_srt_is_used_automatically(tmp_path):
    video = tmp_path / "DJI_0002.MP4"
    video.write_bytes(b"")
    (tmp_path / "DJI_0002.SRT").write_text(SRT, encoding="utf-8")
    assert find_sidecar_srt(video) is not None
    assert load_pitch_source(video).label == "SRT"
    # an explicit value wins over the sidecar
    assert load_pitch_source(video, fixed_pitch=7).at(0) == 7


def test_without_telemetry_the_tilt_is_marked_unknown(tmp_path):
    src = load_pitch_source(tmp_path / "phone.mp4")
    assert src.at(3.0) == 0.0 and not src.is_known
    assert "not set" in src.describe()
    assert PitchSource.fixed(0.0).is_known  # an explicit 0 (level camera) is a real value
