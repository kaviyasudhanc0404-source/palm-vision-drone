"""Video reading and writing.

The writer produces H.264 MP4 (``yuv420p`` + ``faststart``) through the FFmpeg binary bundled
with ``imageio-ffmpeg`` - the format LinkedIn, browsers and phones play everywhere. Without that
package it falls back to OpenCV's MPEG-4 encoder.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image(source: str) -> bool:
    return Path(str(source)).suffix.lower() in IMAGE_EXTS


class VideoReader:
    """Iterates (frame_index, time_s, frame) over a file or a webcam index, every ``stride``-th frame."""

    def __init__(self, source: str | int, stride: int = 1, start_s: float = 0.0, max_frames: int | None = None):
        self.source = int(source) if str(source).isdigit() else str(source)
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.stride = max(1, int(stride))
        self.max_frames = max_frames
        self.start_frame = int(round(start_s * self.fps))
        if self.start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

    @property
    def total(self) -> int | None:
        """Number of frames that will be yielded (None for live sources)."""
        if self.frame_count is None:
            return self.max_frames
        n = (self.frame_count - self.start_frame + self.stride - 1) // self.stride
        return min(n, self.max_frames) if self.max_frames else n

    def __iter__(self):
        index, emitted = self.start_frame, 0
        while self.max_frames is None or emitted < self.max_frames:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield index, index / self.fps, frame
            emitted += 1
            for _ in range(self.stride - 1):
                if not self.cap.grab():
                    return
            index += self.stride
        self.cap.release()


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], crf: int = 18):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _check_writable(self.path)
        self.size = size
        self._gen = None
        self._cv = None
        try:
            import imageio_ffmpeg

            self._gen = imageio_ffmpeg.write_frames(
                str(self.path),
                size,
                fps=fps,
                codec="libx264",
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                quality=None,
                macro_block_size=2,
                ffmpeg_log_level="error",
                output_params=["-crf", str(crf), "-preset", "medium", "-movflags", "+faststart"],
            )
            self._gen.send(None)
            self.codec = "H.264"
        except ImportError:
            log.warning(
                "imageio-ffmpeg not installed - writing MPEG-4 with OpenCV "
                "(pip install imageio-ffmpeg for H.264 / LinkedIn-ready output)"
            )
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.codec = "MPEG-4"

    def write(self, frame: np.ndarray) -> None:
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(frame))
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check_writable(path: Path) -> None:
    """Fail early with a clear message when the output is locked (e.g. still open in a player)."""
    if not path.exists():
        return
    try:
        with open(path, "r+b"):
            pass
    except PermissionError:
        raise PermissionError(
            f"Cannot overwrite {path} - it is open in another program (video player?). "
            "Close it, or pass --out to write somewhere else."
        ) from None


def output_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Output frame size with the long side limited to ``max_side`` (even numbers for H.264)."""
    s = min(1.0, max_side / max(width, height))
    return int(round(width * s / 2)) * 2, int(round(height * s / 2)) * 2
