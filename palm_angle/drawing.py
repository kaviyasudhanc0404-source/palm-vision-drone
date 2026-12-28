"""Low-level drawing primitives for the HUD.

OpenCV draws the anti-aliased geometry; text is rendered with a TrueType font through Pillow
(sharp, proper degree signs) into small cached sprites that are alpha-blended into the frame.
"""

from __future__ import annotations

import math
from functools import cache, lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

AA = cv2.LINE_AA


def hex_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return b, g, r


# --- text ---
_FONT_CANDIDATES = {
    # (file, variable-font weight axis value or None)
    "regular": [("bahnschrift.ttf", 350), ("segoeui.ttf", None), ("DejaVuSans.ttf", None)],
    "medium": [("bahnschrift.ttf", 450), ("seguisb.ttf", None), ("segoeui.ttf", None), ("DejaVuSans.ttf", None)],
    "bold": [("bahnschrift.ttf", 650), ("segoeuib.ttf", None), ("DejaVuSans-Bold.ttf", None)],
}


def _font_dirs() -> list[Path]:
    dirs = [
        Path("C:/Windows/Fonts"),
        Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ]
    try:  # matplotlib always ships DejaVu Sans - a portable fallback
        import matplotlib

        dirs.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except ImportError:
        pass
    return [d for d in dirs if d.is_dir()]


@cache
def _resolve_font(weight: str, custom: str | None) -> tuple[str | None, int | None]:
    if custom:
        return custom, None
    for name, axis in _FONT_CANDIDATES[weight]:
        for d in _font_dirs():
            if (d / name).exists():
                return str(d / name), axis
    return None, None


@lru_cache(maxsize=256)
def _font(weight: str, size: int, custom: str | None):
    path, axis = _resolve_font(weight, custom)
    if path is None:
        return ImageFont.load_default(size)
    font = ImageFont.truetype(path, size)
    if axis is not None:
        try:
            axes = font.get_variation_axes()
            font.set_variation_by_axes([axis] + [a["default"] for a in axes[1:]])
        except (OSError, AttributeError):
            pass
    return font


class TextRenderer:
    """Renders text sprites once and blends them wherever they are needed."""

    def __init__(self, font_path: str | None = None):
        self.font_path = font_path

    @lru_cache(maxsize=4096)
    def _sprite(self, text: str, size: int, weight: str, color: tuple[int, int, int], tracking: float):
        font = _font(weight, size, self.font_path)
        ascent, descent = font.getmetrics()
        pad = max(1, size // 12)
        if tracking:
            widths = [font.getlength(ch) + tracking * size for ch in text]
            width = int(math.ceil(sum(widths) - tracking * size)) + 2 * pad
        else:
            width = int(math.ceil(font.getlength(text))) + 2 * pad
        img = Image.new("RGBA", (max(width, 1), ascent + descent + 2 * pad), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        fill = (*color, 255)  # channels are interpreted as BGR by the caller
        if tracking:
            x = pad
            for ch, w in zip(text, widths):
                draw.text((x, pad), ch, font=font, fill=fill)
                x += w
        else:
            draw.text((pad, pad), text, font=font, fill=fill)
        arr = np.asarray(img, dtype=np.float32)
        # ink rows: tight vertical box keeps anchors visually centred
        alpha = arr[..., 3]
        rows = np.where(alpha.max(1) > 0)[0]
        top, bottom = (pad + int(ascent * 0.18), pad + ascent) if rows.size == 0 else (rows[0], rows[-1] + 1)
        return arr, (top, bottom, pad)

    def size(self, text: str, size: int, weight: str = "regular", tracking: float = 0.0) -> tuple[int, int]:
        arr, (top, bottom, pad) = self._sprite(text, size, weight, (255, 255, 255), tracking)
        return arr.shape[1] - 2 * pad, bottom - top

    def draw(
        self,
        img: np.ndarray,
        text: str,
        xy,
        size: int,
        color,
        weight: str = "regular",
        anchor: str = "lt",
        alpha: float = 1.0,
        tracking: float = 0.0,
    ) -> tuple[int, int, int, int]:
        """Draw text; ``anchor`` = horizontal (l/m/r) + vertical (t/m/b) of the ink box.

        Returns the ink box (x0, y0, x1, y1).
        """
        if not text:
            return (int(xy[0]),) * 2 + (int(xy[1]),) * 2
        arr, (top, bottom, pad) = self._sprite(text, int(size), weight, tuple(int(c) for c in color), tracking)
        w, h = arr.shape[1] - 2 * pad, bottom - top
        x, y = xy
        x -= {"l": 0, "m": w / 2, "r": w}[anchor[0]]
        y -= {"t": 0, "m": h / 2, "b": h}[anchor[1]]
        x0, y0 = int(round(x)) - pad, int(round(y)) - top
        blend_sprite(img, arr, x0, y0, alpha)
        return int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))


def blend_sprite(img: np.ndarray, sprite: np.ndarray, x0: int, y0: int, alpha: float = 1.0) -> None:
    H, W = img.shape[:2]
    h, w = sprite.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = sprite[sy0 : sy0 + dy1 - dy0, sx0 : sx0 + dx1 - dx0]
    a = s[..., 3:4] * (alpha / 255.0)
    roi = img[dy0:dy1, dx0:dx1]
    roi[:] = (roi * (1 - a) + s[..., :3] * a).astype(np.uint8)


# --- shapes ---
@lru_cache(maxsize=512)
def _rounded_mask(w: int, h: int, r: int) -> np.ndarray:
    """Anti-aliased rounded-rectangle coverage mask (h, w, 1), values 0..1 (4x supersampled)."""
    k = 4
    m = np.zeros((h * k, w * k), np.uint8)
    r = max(0, min(r, w // 2, h // 2)) * k
    if r == 0:
        m[:] = 255
    else:
        cv2.rectangle(m, (r, 0), (w * k - 1 - r, h * k - 1), 255, -1)
        cv2.rectangle(m, (0, r), (w * k - 1, h * k - 1 - r), 255, -1)
        for cx, cy in ((r, r), (w * k - 1 - r, r), (r, h * k - 1 - r), (w * k - 1 - r, h * k - 1 - r)):
            cv2.circle(m, (cx, cy), r, 255, -1)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return (m.astype(np.float32) / 255.0)[..., None]


def _blend_uniform(img, x0, y0, x1, y1, color, alpha: float) -> None:
    """Blend a solid colour into a rectangle (one table lookup per pixel)."""
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = cv2.LUT(roi, _blend_lut(tuple(int(c) for c in color), round(float(alpha), 3)))


@lru_cache(maxsize=256)
def _blend_lut(color: tuple[int, int, int], alpha: float) -> np.ndarray:
    """Per-channel lookup table for v -> v * (1 - alpha) + color * alpha."""
    v = np.arange(256, dtype=np.float32)[:, None]
    lut = v * (1 - alpha) + np.array(color, np.float32) * alpha + 0.5
    return np.clip(lut, 0, 255).astype(np.uint8).reshape(1, 256, 3)


def fill_rounded(img, rect, color, alpha: float = 1.0, radius: int = 0) -> None:
    """Translucent rounded rectangle (rect = x0, y0, x1, y1)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    r = max(0, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    # straight middle band: uniform alpha
    _blend_uniform(img, cx0, max(cy0, y0 + r), cx1, min(cy1, y1 - r), color, alpha)
    if r == 0:
        return
    # rounded top and bottom bands: per-pixel coverage
    mask = _rounded_mask(x1 - x0, y1 - y0, r)
    col = np.array(color, np.float32)
    for by0, by1 in ((y0, y0 + r), (y1 - r, y1)):
        a, b = max(cy0, by0), min(cy1, by1)
        if b <= a:
            continue
        m = mask[a - y0 : b - y0, cx0 - x0 : cx1 - x0] * alpha
        roi = img[a:b, cx0:cx1]
        roi[:] = (roi * (1 - m) + col * m).astype(np.uint8)


def stroke_rounded(img, rect, color, thickness: int = 1, radius: int = 0) -> None:
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    r = max(0, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    t = max(1, int(thickness))
    if r == 0:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, t, AA)
        return
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, t, AA)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, t, AA)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, t, AA)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, t, AA)
    for (cx, cy), start in (
        ((x0 + r, y0 + r), 180),
        ((x1 - r, y0 + r), 270),
        ((x1 - r, y1 - r), 0),
        ((x0 + r, y1 - r), 90),
    ):
        cv2.ellipse(img, (cx, cy), (r, r), 0, start, start + 90, color, t, AA)


def corner_brackets(img, rect, color, thickness: int, length_frac: float = 0.22, radius: int = 0) -> None:
    """Four L-shaped corner marks - the modern 'tracking box' look."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    L = int(max(6, min(x1 - x0, y1 - y0) * length_frac))
    r = max(0, min(int(radius), L // 2))
    t = max(1, int(thickness))
    for (cx, cy), sx, sy in (((x0, y0), 1, 1), ((x1, y0), -1, 1), ((x0, y1), 1, -1), ((x1, y1), -1, -1)):
        cv2.line(img, (cx + sx * r, cy), (cx + sx * L, cy), color, t, AA)
        cv2.line(img, (cx, cy + sy * r), (cx, cy + sy * L), color, t, AA)
        if r:
            start = {(1, 1): 180, (-1, 1): 270, (-1, -1): 0, (1, -1): 90}[(sx, sy)]
            cv2.ellipse(img, (cx + sx * r, cy + sy * r), (r, r), 0, start, start + 90, color, t, AA)


def dashed_line(img, p0, p1, color, thickness: int = 1, dash: int = 12, gap: int = 8) -> None:
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    s = 0.0
    while s < length:
        e = min(s + dash, length)
        cv2.line(
            img,
            (int(x0 + ux * s), int(y0 + uy * s)),
            (int(x0 + ux * e), int(y0 + uy * e)),
            color,
            max(1, int(thickness)),
            AA,
        )
        s = e + gap


def blend_layer(img: np.ndarray, layer: np.ndarray, alpha: float) -> None:
    """Blend a full-frame drawing layer onto the frame (untouched pixels stay identical)."""
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def clip_segment(p0, p1, w: int, h: int):
    """Clip a line segment to the frame; returns None when it lies outside."""
    ok, a, b = cv2.clipLine((0, 0, int(w), int(h)), (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])))
    return (a, b) if ok else None
