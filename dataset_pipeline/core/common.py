"""Shared helpers: logging, label parsing, image I/O, hashing, quality metrics."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dataset_pipeline.config import DATASETS_ROOT, IMAGE_EXTS, SOURCES, UNIFIED_NAMES

LONG_PREFIX = "\\\\?\\"
RF_RE = re.compile(r"\.rf\.[0-9a-f]{32}$")


def lp(path) -> str:
    """Windows extended-length path (bypasses the 260-char MAX_PATH limit)."""
    s = str(path)
    if os.name != "nt" or s.startswith(LONG_PREFIX):
        return s
    return LONG_PREFIX + os.path.abspath(s)


def get_logger(name: str, logfile: Path | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


# --- file discovery ---
def source_stem(filename: str) -> str:
    """Roboflow names files '<orig>_<ext>.rf.<hash>.jpg'. Return '<orig>_<ext>'."""
    return RF_RE.sub("", Path(filename).stem)


def iter_source_images(key: str):
    """Yield (split, image_path, label_path) for one source dataset."""
    root = DATASETS_ROOT / SOURCES[key]["folder"]
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                yield split_dir.name, img, lbl_dir / (img.stem + ".txt")


def orphan_labels(key: str):
    root = DATASETS_ROOT / SOURCES[key]["folder"]
    out = []
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        lbl_dir, img_dir = split_dir / "labels", split_dir / "images"
        if not lbl_dir.is_dir():
            continue
        stems = {p.stem for p in img_dir.iterdir()} if img_dir.is_dir() else set()
        out += [(split_dir.name, p) for p in lbl_dir.glob("*.txt") if p.stem not in stems]
    return out


# --- labels ---
@dataclass
class LabelRow:
    line_no: int
    cls: int
    xc: float
    yc: float
    w: float
    h: float
    kind: str  # "bbox" | "polygon"


@dataclass
class ParsedLabel:
    rows: list = field(default_factory=list)
    errors: list = field(default_factory=list)  # (line_no, reason, raw)
    exists: bool = True
    empty: bool = False


def parse_label_file(path: Path) -> ParsedLabel:
    """Parse a YOLO detection or segmentation label file.

    Polygon rows (class x1 y1 x2 y2 ... with >=3 points) are converted to their
    tight axis-aligned bounding box. Rows are never silently dropped: any
    malformed row is returned in ``errors``.
    """
    pl = ParsedLabel()
    if not Path(lp(path)).exists():
        pl.exists = False
        return pl
    text = Path(lp(path)).read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        pl.empty = True
        return pl
    for i, ln in enumerate(lines, 1):
        tok = ln.split()
        try:
            cls_f = float(tok[0])
            vals = [float(t) for t in tok[1:]]
        except ValueError:
            pl.errors.append((i, "non-numeric token", ln))
            continue
        if cls_f != int(cls_f) or cls_f < 0:
            pl.errors.append((i, "invalid class id", ln))
            continue
        cls = int(cls_f)
        if any(not np.isfinite(v) for v in vals):
            pl.errors.append((i, "non-finite coordinate", ln))
            continue
        if len(vals) == 4:
            xc, yc, w, h = vals
            kind = "bbox"
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = np.array(vals[0::2]), np.array(vals[1::2])
            if xs.min() < -0.01 or ys.min() < -0.01 or xs.max() > 1.01 or ys.max() > 1.01:
                pl.errors.append((i, "polygon coordinates outside [0,1]", ln))
                continue
            xs, ys = np.clip(xs, 0, 1), np.clip(ys, 0, 1)
            x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
            xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            kind = "polygon"
        else:
            pl.errors.append((i, f"unexpected token count {len(tok)}", ln))
            continue
        pl.rows.append(LabelRow(i, cls, float(xc), float(yc), float(w), float(h), kind))
    return pl


def validate_box(r: LabelRow, img_w: int, img_h: int, min_px: float):
    """Return (ok, reason, fixed_row). Tiny float overshoot (<=1%) is clipped."""
    x1, y1 = r.xc - r.w / 2, r.yc - r.h / 2
    x2, y2 = r.xc + r.w / 2, r.yc + r.h / 2
    tol = 0.01
    if r.w <= 0 or r.h <= 0:
        return False, "non-positive width/height", None
    if x1 < -tol or y1 < -tol or x2 > 1 + tol or y2 > 1 + tol:
        return False, "box outside image bounds", None
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
    w, h = x2 - x1, y2 - y1
    if w * img_w < min_px or h * img_h < min_px:
        return False, f"degenerate box (<{min_px}px)", None
    return True, "", LabelRow(r.line_no, r.cls, (x1 + x2) / 2, (y1 + y2) / 2, w, h, r.kind)


def iou_xywh(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# --- images ---
def read_image(path: Path):
    """Unicode-safe imread. Returns BGR array or None."""
    try:
        data = np.fromfile(lp(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image(path: Path, img, quality: int = 95) -> bool:
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(lp(path))
    return ok


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(lp(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_box(img, tol: int = 12, symmetric: bool = True):
    """Detect uniform letterbox padding (black or white edges).

    Roboflow "Fit" letterboxing is centred, so with ``symmetric`` the pad is the
    minimum of the two opposite sides. This stops over-exposed white sky or a
    dark ground strip from being mistaken for padding.
    Returns (x0, y0, x1, y1) of the content region (exclusive end)."""
    x0, y0, x1, y1 = _raw_content_box(img, tol)
    h, w = img.shape[:2]
    if symmetric:
        py = min(y0, h - y1)
        px = min(x0, w - x1)
        x0, y0, x1, y1 = px, py, w - px, h - py
    return x0, y0, x1, y1


def _raw_content_box(img, tol: int = 12):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = g.shape

    def is_pad(line):
        v = line[0]
        return (v < 15 or v > 240) and np.abs(line - v).max() <= tol

    y0 = 0
    while y0 < h - 1 and is_pad(g[y0]):
        y0 += 1
    y1 = h
    while y1 > y0 + 1 and is_pad(g[y1 - 1]):
        y1 -= 1
    x0 = 0
    while x0 < w - 1 and is_pad(g[y0:y1, x0]):
        x0 += 1
    x1 = w
    while x1 > x0 + 1 and is_pad(g[y0:y1, x1 - 1]):
        x1 -= 1
    # Ignore tiny "padding" that is really just dark/bright image borders.
    if (y0 + (h - y1)) < 4:
        y0, y1 = 0, h
    if (x0 + (w - x1)) < 4:
        x0, x1 = 0, w
    return x0, y0, x1, y1


def _dct_hash(gray32: np.ndarray) -> int:
    d = cv2.dct(np.float32(gray32))[:8, :8]
    med = np.median(d.flatten()[1:])
    bits = (d > med).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


# The 8 symmetries of the square (dihedral group D4) as array ops and as the
# matching transform of normalised (x, y) coordinates (x right, y down).
DIHEDRAL = {
    0: (lambda a: a, lambda x, y: (x, y)),
    1: (lambda a: np.rot90(a, 1), lambda x, y: (y, 1 - x)),  # rot 90 CCW
    2: (lambda a: np.rot90(a, 2), lambda x, y: (1 - x, 1 - y)),  # rot 180
    3: (lambda a: np.rot90(a, 3), lambda x, y: (1 - y, x)),  # rot 90 CW
    4: (lambda a: a[:, ::-1], lambda x, y: (1 - x, y)),  # h-flip
    5: (lambda a: np.rot90(a[:, ::-1], 1), lambda x, y: (y, x)),  # transpose
    6: (lambda a: a[::-1, :], lambda x, y: (x, 1 - y)),  # v-flip
    7: (lambda a: np.rot90(a[:, ::-1], 3), lambda x, y: (1 - y, 1 - x)),  # anti-transpose
}
DIHEDRAL_NAMES = {
    0: "identity",
    1: "rot90ccw",
    2: "rot180",
    3: "rot90cw",
    4: "hflip",
    5: "transpose",
    6: "vflip",
    7: "antitranspose",
}


def dihedral_box(t: int, xc, yc, w, h):
    """Transform a normalised box by dihedral op t."""
    nx, ny = DIHEDRAL[t][1](xc, yc)
    if t in (1, 3, 5, 7):
        w, h = h, w
    return nx, ny, w, h


def perceptual_hashes(img, cbox=None):
    """64-bit pHash of the de-padded content region for all 8 dihedral
    orientations (index t = hash of the image after transform t), a 64-bit
    dHash, and a 48x48 grey thumbnail used to confirm duplicate candidates."""
    x0, y0, x1, y1 = cbox if cbox is not None else content_box(img)
    c = img[y0:y1, x0:x1]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    g32 = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
    phs = [_dct_hash(np.ascontiguousarray(DIHEDRAL[t][0](g32))) for t in range(8)]
    g9 = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    dbits = (g9[:, 1:] > g9[:, :-1]).flatten()
    dh = int("".join("1" if b else "0" for b in dbits), 2)
    thumb = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA)
    return phs, dh, thumb, (x0, y0, x1, y1)


def quality_metrics(img, cbox):
    x0, y0, x1, y1 = cbox
    c = img[y0:y1, x0:x1]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    scale = 512.0 / max(g.shape)
    g = cv2.resize(g, (max(1, int(g.shape[1] * scale)), max(1, int(g.shape[0] * scale))))
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return blur, float(g.mean()), float(g.std())


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_final_label(path: Path):
    rows, errors = [], []
    text = Path(lp(path)).read_text(encoding="utf-8")
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        t = ln.split()
        if len(t) != 5:
            errors.append(f"line {i}: {len(t)} tokens")
            continue
        try:
            c = int(t[0])
            x, y, w, h = map(float, t[1:])
        except ValueError:
            errors.append(f"line {i}: non-numeric")
            continue
        if c not in UNIFIED_NAMES:
            errors.append(f"line {i}: class {c} out of range")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"line {i}: coordinate out of range")
        if x - w / 2 < -1e-6 or y - h / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f"line {i}: box exceeds image")
        rows.append((c, x, y, w, h))
    return rows, errors
