"""Heads-up display drawn on every output frame.

Layout (scales with the frame, works for landscape and portrait video):

* top-left   - info card: vertical / horizontal angle, camera tilt, target, detections, 10 s sparkline
* below it   - FFB ripeness card: bunches counted per grade (when a ripeness model is loaded)
* top-right  - status pill (palm detected / holding / searching) and timecode
* right edge - vertical-angle scale (Y axis), aligned with the real image rows
* bottom     - horizontal-angle scale (X axis)
* scene      - horizon line and camera axis, target reticle with its X / Y legs, detection boxes;
               graded bunches are drawn in the colour of their ripeness grade
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import Detection
from .drawing import (
    AA,
    TextRenderer,
    blend_layer,
    clip_segment,
    corner_brackets,
    dashed_line,
    fill_rounded,
    hex_bgr,
    stroke_rounded,
)
from .geometry import CameraModel
from .ripeness import Grade, grade_name
from .targeting import AngleHistory

DISPLAY_NAMES = {"palm_tree": "Palm tree", "trunk": "Trunk", "ffb": "FFB", "frond": "Frond", "flower": "Flower"}


@dataclass(frozen=True)
class Theme:
    panel: tuple = hex_bgr("#0B1220")
    panel_edge: tuple = hex_bgr("#243044")
    text: tuple = hex_bgr("#F8FAFC")
    muted: tuple = hex_bgr("#94A3B8")
    scale_text: tuple = hex_bgr("#CBD5E1")
    dark_text: tuple = hex_bgr("#0B1220")
    vertical: tuple = hex_bgr("#22D3EE")  # cyan  - vertical angle / Y axis
    horizontal: tuple = hex_bgr("#C4B5FD")  # violet - horizontal angle / X axis
    axis: tuple = hex_bgr("#E2E8F0")
    ok: tuple = hex_bgr("#34D399")
    hold: tuple = hex_bgr("#FBBF24")
    idle: tuple = hex_bgr("#94A3B8")
    classes: dict = field(
        default_factory=lambda: {
            "palm_tree": hex_bgr("#34D399"),
            "trunk": hex_bgr("#FBBF24"),
            "ffb": hex_bgr("#FB7185"),
            "frond": hex_bgr("#A3E635"),
            "flower": hex_bgr("#F0ABFC"),
        }
    )
    grades: dict = field(
        default_factory=lambda: {
            "unripe": hex_bgr("#4ADE80"),
            "underripe": hex_bgr("#FACC15"),
            "ripe": hex_bgr("#FB923C"),
            "overripe": hex_bgr("#EF4444"),
            "emptybunch": hex_bgr("#A8A29E"),
        }
    )

    def class_color(self, label: str):
        return self.classes.get(label, self.axis)

    def grade_color(self, grade: str):
        return self.grades.get(grade.lower(), self.class_color("ffb"))


@dataclass
class HudState:
    t: float
    frame_index: int
    pitch: float
    pitch_source: str  # "SRT", "CSV" or "FIXED"
    detections: list[Detection]  # output-frame coordinates
    target: Detection | None
    target_state: str  # "locked", "holding" or "searching"
    target_point: tuple[float, float] | None
    vertical: float | None  # smoothed target angles (deg)
    horizontal: float | None
    history: AngleHistory
    grades: list[Grade | None] | None = None  # ripeness grade per detection (None = not a graded bunch)
    bunch_counts: dict[str, int] | None = None  # bunches counted per grade; None = no ripeness card
    bunch_weight_kg: float | None = None  # estimated weight of the counted bunches; None = no weight row
    bunch_sizes: list[tuple[str, int, str]] | None = None  # (size class, bunches, weight range); None = no tiles


def fmt_angle(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "--"
    return f"{v:+.{digits}f}°"


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.replace("_", " ").capitalize())


class Hud:
    def __init__(
        self,
        camera: CameraModel,
        theme: Theme | None = None,
        brand: str | None = None,
        font: str | None = None,
        show_scales: bool = True,
    ):
        self.cam = camera
        self.theme = theme or Theme()
        self.brand = brand
        self.text = TextRenderer(font)
        self.show_scales = show_scales
        self.W, self.H = camera.width, camera.height
        self.u = min(self.W, self.H) / 1080.0
        self.margin = self.px(28)
        self.deg_px = camera.focal_px * np.pi / 180  # pixels per degree near the image centre
        self.card: tuple[int, int, int, int] | None = None  # ripeness card rectangle of the current frame

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    # --- public ---
    def render(self, img: np.ndarray, s: HudState) -> np.ndarray:
        self.card = (
            self._card_rect(len(s.bunch_counts), s.bunch_weight_kg is not None, s.bunch_sizes is not None)
            if s.bunch_counts is not None
            else None
        )
        layer = img.copy()
        self._scene_axes(layer, s)
        self._target_legs(layer, s)
        blend_layer(img, layer, 0.75)

        grades = s.grades or [None] * len(s.detections)
        target_grade = None
        for d, g in zip(s.detections, grades):
            if s.target is not None and d.track_id is not None and d.track_id == s.target.track_id:
                target_grade = g
            else:
                self._box(img, d, g)
        if s.target is not None:
            self._target(img, s, target_grade)
        self._crosshair(img)
        if self.show_scales:
            self._vertical_scale(img, s)
            self._horizontal_scale(img, s)
        self._panel(img, s)
        if s.bunch_counts is not None:
            self._ripeness_card(img, s.bunch_counts, s.bunch_weight_kg, s.bunch_sizes)
        self._status(img, s)
        if self.brand:
            self._caption(img, self.brand, self.margin, self.H - self.px(16), self.theme.ok, anchor="lb")
        return img

    # --- scene ---
    def _scene_axes(self, layer, s: HudState):
        th = self.theme
        cx = int(self.cam.cx)
        dashed_line(layer, (cx, 0), (cx, self.H), th.axis, self.px(1.6), self.px(10), self.px(10))
        yh = self.cam.horizon_row(s.pitch)
        if yh is not None and 0 <= yh < self.H:
            dashed_line(layer, (0, int(yh)), (self.W, int(yh)), th.axis, self.px(1.6), self.px(18), self.px(10))

    def _target_legs(self, layer, s: HudState):
        if s.target_point is None:
            return
        th = self.theme
        tx, ty = s.target_point
        yh = self.cam.horizon_row(s.pitch)
        cx = self.cam.cx
        thick = self.px(2.4)
        if yh is not None and -self.H < yh < 2 * self.H:
            seg = clip_segment((cx, yh), (tx, yh), self.W, self.H)
            if seg:
                cv2.line(layer, seg[0], seg[1], th.horizontal, thick, AA)
            seg = clip_segment((tx, yh), (tx, ty), self.W, self.H)
        else:  # horizon far outside the frame: draw the Y leg to the frame edge
            seg = clip_segment((tx, ty), (tx, self.H if s.pitch > 0 else 0), self.W, self.H)
        if seg:
            cv2.line(layer, seg[0], seg[1], th.vertical, thick, AA)

    def _crosshair(self, img):
        cx, cy = int(self.cam.cx), int(self.cam.cy)
        r, g, t = self.px(9), self.px(16), self.px(1.6)
        col = self.theme.axis
        cv2.circle(img, (cx, cy), r, col, t, AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(
                img,
                (cx + dx * (r + self.px(4)), cy + dy * (r + self.px(4))),
                (cx + dx * (r + g), cy + dy * (r + g)),
                col,
                t,
                AA,
            )

    # --- boxes ---
    def _reserved(self) -> list[tuple[int, int, int, int]]:
        """Screen areas covered by HUD panels - box labels are moved out of them."""
        m, px = self.margin, self.px
        areas = [(m, m, m + px(400), m + px(452)), (self.W - m - px(330), m, self.W - m, m + px(96))]
        return areas + [self.card] if self.card else areas

    def _box_label(self, img, box, label: str, bg, fg, size: int):
        """Label pill on the box: above its top-left corner, or the first free alternative position."""
        tw, tht = self.text.size(label, size, "bold")
        padx, pady = self.px(9), self.px(6)
        w, h = tw + 2 * padx, tht + 2 * pady
        x0, y0, x1, _ = (int(v) for v in box)
        gap = self.px(6)
        candidates = [(x0, y0 - gap - h), (x0 + gap, y0 + gap), (x1 - w, y0 - gap - h), (x1 - w - gap, y0 + gap)]
        clamp = [
            (int(np.clip(x, 0, max(0, self.W - w))), int(np.clip(y, 0, max(0, self.H - h)))) for x, y in candidates
        ]
        free = [c for c in clamp if not any(_overlap((c[0], c[1], c[0] + w, c[1] + h), r) for r in self._reserved())]
        px0, py0 = (free or clamp)[0]
        fill_rounded(img, (px0, py0, px0 + w, py0 + h), bg, 0.92, radius=h // 2)
        self.text.draw(img, label, (px0 + padx, py0 + h / 2), size, fg, "bold", anchor="lm")

    def _box(self, img, d: Detection, grade: Grade | None = None):
        if grade is None:
            col = self.theme.class_color(d.label)
            label = f"{display_name(d.label)}  {d.conf * 100:.0f}%"
        else:
            col = self.theme.grade_color(grade.name)
            label = f"{display_name(d.label)}  ·  {grade_name(grade.name)}  {grade.conf * 100:.0f}%"
            if grade.kg is not None:
                label += f"  ·  ~{grade.kg:.0f} kg"
        stroke_rounded(img, d.box, col, self.px(1.4), radius=self.px(8))
        corner_brackets(img, d.box, col, self.px(3.5), 0.2, radius=self.px(8))
        self._box_label(img, d.box, label, col, self.theme.dark_text, self.px(17))

    def _target(self, img, s: HudState, grade: Grade | None = None):
        th = self.theme
        d = s.target
        col = th.class_color(d.label) if grade is None else th.grade_color(grade.name)
        holding = s.target_state == "holding"
        if not holding:
            with _Glow(img, d.box, self.px(12), 0.35) as glow:
                corner_brackets(glow.layer, glow.local(d.box), col, self.px(14), 0.24, radius=self.px(10))
            fill_rounded(img, d.box, col, 0.12, radius=self.px(10))
        stroke_rounded(img, d.box, col, self.px(2), radius=self.px(10))
        corner_brackets(img, d.box, th.text if not holding else th.hold, self.px(5), 0.24, radius=self.px(10))
        tag = f"TARGET  ·  {display_name(d.label)}" + (f"  #{d.track_id}" if d.track_id is not None else "")
        if grade is not None:
            tag += f"  ·  {grade_name(grade.name)}"
            if grade.kg is not None:
                tag += f"  ·  ~{grade.kg:.0f} kg"
        if holding:
            tag = "HOLD  ·  " + display_name(d.label)
        self._box_label(img, d.box, tag, th.text, th.dark_text, self.px(18))

        if s.target_point is None:
            return
        tx, ty = (int(v) for v in s.target_point)
        r = self.px(15)
        with _Glow(img, (tx - r, ty - r, tx + r, ty + r), self.px(10), 0.3) as glow:
            cv2.circle(glow.layer, glow.local_pt(tx, ty), r, th.vertical, self.px(9), AA)
        cv2.circle(img, (tx, ty), r, th.vertical, self.px(2.5), AA)
        cv2.circle(img, (tx, ty), self.px(4), th.text, -1, AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(
                img,
                (tx + dx * (r - self.px(5)), ty + dy * (r - self.px(5))),
                (tx + dx * (r + self.px(9)), ty + dy * (r + self.px(9))),
                th.vertical,
                self.px(2.5),
                AA,
            )
        self._angle_tag(img, tx, ty, s)

    def _angle_tag(self, img, tx, ty, s: HudState):
        th = self.theme
        size = self.px(21)
        v_txt, h_txt = f"V {fmt_angle(s.vertical)}", f"H {fmt_angle(s.horizontal)}"
        vw, vh = self.text.size(v_txt, size, "bold")
        hw, _ = self.text.size(h_txt, size, "bold")
        padx, pady, gap = self.px(12), self.px(9), self.px(16)
        w, h = vw + hw + gap + 2 * padx, vh + 2 * pady
        x0 = tx + self.px(30)
        if x0 + w > self.W - self.margin - self.px(80):
            x0 = tx - self.px(30) - w
        y0 = int(np.clip(ty - h - self.px(14), 0, self.H - h))
        fill_rounded(img, (x0, y0, x0 + w, y0 + h), th.panel, 0.82, radius=self.px(10))
        stroke_rounded(img, (x0, y0, x0 + w, y0 + h), th.panel_edge, 1, radius=self.px(10))
        self.text.draw(img, v_txt, (x0 + padx, y0 + h / 2), size, th.vertical, "bold", anchor="lm")
        self.text.draw(img, h_txt, (x0 + padx + vw + gap, y0 + h / 2), size, th.horizontal, "bold", anchor="lm")

    def _caption(self, img, label: str, x, y, accent, anchor="lb"):
        """Small dark pill with an accent bar - titles for the scales and the footer."""
        size = self.px(14)
        tw, tht = self.text.size(label, size, "bold", tracking=0.1)
        w, h = tw + self.px(30), tht + self.px(14)
        x0 = x if anchor[0] == "l" else x - w
        y0 = y - h if anchor[1] == "b" else y
        fill_rounded(img, (x0, y0, x0 + w, y0 + h), self.theme.panel, 0.78, radius=self.px(8))
        cv2.rectangle(img, (x0 + self.px(9), y0 + self.px(7)), (x0 + self.px(12), y0 + h - self.px(7)), accent, -1)
        self.text.draw(
            img, label, (x0 + self.px(19), y0 + h / 2), size, self.theme.text, "bold", anchor="lm", tracking=0.1
        )

    # --- scales ---
    def _ticks(self, span_deg: float):
        minor = 1 if self.deg_px >= self.px(9) else 5
        label = 5 if self.deg_px * 5 >= self.px(70) else 10
        return minor, label

    def _vertical_scale(self, img, s: HudState):
        th = self.theme
        w = self.px(64)
        x1 = self.W - self.margin
        x0 = x1 - w
        y0, y1 = int(self.H * 0.15), int(self.H * 0.85) - self.px(40)
        fill_rounded(img, (x0, y0, x1, y1), th.panel, 0.72, radius=self.px(12))
        self._caption(img, "Y  VERTICAL", x1, y0 - self.px(8), th.vertical, anchor="rb")
        minor, every = self._ticks(0)
        lo = int(np.floor(s.pitch - 90))
        for e in range(lo - lo % minor, 91, minor):
            if e < -90:
                continue
            y = self.cam.row_of_elevation(e, s.pitch)
            if y is None or not (y0 + self.px(10) <= y <= y1 - self.px(10)):
                continue
            y = int(y)
            major = e % every == 0
            length = self.px(16) if major else self.px(8)
            col = th.text if e == 0 else th.axis
            cv2.line(img, (x0, y), (x0 + length, y), col, self.px(2) if major else 1, AA)
            if major:
                self.text.draw(
                    img,
                    fmt_angle(e, 0) if e else "0°",
                    (x1 - self.px(9), y),
                    self.px(15),
                    th.text if e == 0 else th.scale_text,
                    "bold" if e == 0 else "medium",
                    anchor="rm",
                )
        if s.vertical is not None:
            y = self.cam.row_of_elevation(s.vertical, s.pitch)
            y = (y0 if s.vertical > s.pitch else y1) if y is None else y
            y = int(np.clip(y, y0, y1))
            label = fmt_angle(s.vertical)
            tw, tht = self.text.size(label, self.px(17), "bold")
            bw, bh = tw + self.px(16), tht + self.px(14)
            bx1 = x0 - self.px(6)
            fill_rounded(img, (bx1 - bw, y - bh // 2, bx1, y + bh // 2), th.vertical, 0.95, radius=self.px(7))
            pts = np.array([(bx1, y - self.px(6)), (bx1 + self.px(7), y), (bx1, y + self.px(6))], np.int32)
            cv2.fillConvexPoly(img, pts, th.vertical, AA)
            self.text.draw(img, label, (bx1 - bw / 2, y), self.px(17), th.dark_text, "bold", anchor="mm")

    def _horizontal_scale(self, img, s: HudState):
        th = self.theme
        frac = 0.56 if self.W >= self.H else 0.74
        x0 = int(self.W * (1 - frac) / 2)
        x1 = self.W - x0
        y1 = self.H - self.px(58)
        y0 = y1 - self.px(52)
        if self.card and self.card[3] > y0 - self.px(30):  # a tall ripeness card reaches down here: start right of it
            x0 = max(x0, self.card[2] + self.px(16))
        fill_rounded(img, (x0, y0, x1, y1), th.panel, 0.72, radius=self.px(12))
        self._caption(img, "X  HORIZONTAL", x0, y0 - self.px(8), th.horizontal, anchor="lb")
        minor, every = self._ticks(0)
        for a in range(-90, 91, minor):
            x = self.cam.column_of_azimuth(a)
            if x is None or not (x0 + self.px(14) <= x <= x1 - self.px(14)):
                continue
            x = int(x)
            major = a % every == 0
            length = self.px(14) if major else self.px(7)
            col = th.text if a == 0 else th.axis
            cv2.line(img, (x, y0), (x, y0 + length), col, self.px(2) if major else 1, AA)
            if major:
                self.text.draw(
                    img,
                    fmt_angle(a, 0) if a else "0°",
                    (x, y1 - self.px(8)),
                    self.px(15),
                    th.text if a == 0 else th.scale_text,
                    "bold" if a == 0 else "medium",
                    anchor="mb",
                )
        if s.horizontal is not None:
            x = self.cam.column_of_azimuth(s.horizontal)
            x = (x1 if s.horizontal > 0 else x0) if x is None else x
            x = int(np.clip(x, x0, x1))
            label = fmt_angle(s.horizontal)
            tw, tht = self.text.size(label, self.px(17), "bold")
            bw, bh = tw + self.px(16), tht + self.px(14)
            by0 = y0 - self.px(8) - bh
            fill_rounded(img, (x - bw // 2, by0, x + bw // 2, by0 + bh), th.horizontal, 0.95, radius=self.px(7))
            pts = np.array(
                [(x - self.px(6), by0 + bh), (x, by0 + bh + self.px(7)), (x + self.px(6), by0 + bh)], np.int32
            )
            cv2.fillConvexPoly(img, pts, th.horizontal, AA)
            self.text.draw(img, label, (x, by0 + bh / 2), self.px(17), th.dark_text, "bold", anchor="mm")

    # --- panels ---
    def _panel(self, img, s: HudState):
        th, px, T = self.theme, self.px, self.text
        x0 = y0 = self.margin
        w = px(400)
        pad = px(22)
        ix0, ix1 = x0 + pad, x0 + w - pad
        h = px(452)
        fill_rounded(img, (x0, y0, x0 + w, y0 + h), th.panel, 0.74, radius=px(20))
        stroke_rounded(img, (x0, y0, x0 + w, y0 + h), th.panel_edge, 1, radius=px(20))

        # header
        y = y0 + pad
        cv2.circle(img, (ix0 + px(6), y + px(11)), px(6), th.ok, -1, AA)
        T.draw(img, "PALM TREE ANGLE", (ix0 + px(22), y + px(11)), px(22), th.text, "bold", anchor="lm", tracking=0.05)
        y += px(32)
        T.draw(img, "YOLO26 detection  ·  camera geometry", (ix0, y), px(15), th.muted, "regular")
        y += px(32)
        cv2.line(img, (ix0, y), (ix1, y), th.panel_edge, 1, AA)
        y += px(16)

        # metric tiles
        gap = px(12)
        tw = (ix1 - ix0 - gap) // 2
        th_ = px(122)
        tilt_known = s.pitch_source != "NOT SET"
        above, below, level = (
            ("above horizon", "below horizon", "level") if tilt_known else ("above centre", "below centre", "centre")
        )
        for i, (name, value, color, caption) in enumerate(
            (
                ("VERTICAL", s.vertical, th.vertical, _side(s.vertical, above, below, level)),
                (
                    "HORIZONTAL",
                    s.horizontal,
                    th.horizontal,
                    _side(s.horizontal, "right of heading", "left of heading", "on heading"),
                ),
            )
        ):
            tx0 = ix0 + i * (tw + gap)
            fill_rounded(img, (tx0, y, tx0 + tw, y + th_), th.text, 0.06, radius=px(14))
            cv2.rectangle(img, (tx0 + px(14), y + px(16)), (tx0 + px(17), y + px(30)), color, -1)
            T.draw(img, name, (tx0 + px(24), y + px(23)), px(13), th.muted, "bold", anchor="lm", tracking=0.12)
            T.draw(
                img,
                fmt_angle(value),
                (tx0 + px(14), y + px(70)),
                px(44),
                color if value is not None else th.muted,
                "bold",
                anchor="lm",
            )
            T.draw(img, caption, (tx0 + px(14), y + th_ - px(16)), px(14), th.muted, "regular", anchor="lb")
        y += th_ + px(14)

        # detail rows
        def row(label, value, color=th.text, dot=None):
            nonlocal y
            T.draw(img, label, (ix0, y + px(14)), px(16), th.muted, "regular", anchor="lm")
            box = T.draw(img, value, (ix1, y + px(14)), px(16), color, "medium", anchor="rm")
            if dot is not None:
                cv2.circle(img, (box[0] - px(12), y + px(14)), px(5), dot, -1, AA)
            y += px(32)

        if tilt_known:
            row("Camera tilt", f"{fmt_angle(s.pitch)}   {s.pitch_source}")
        else:
            row("Camera tilt", "not set", th.muted)
        if s.target is not None:
            t = s.target
            tid = f"  #{t.track_id}" if t.track_id is not None else ""
            row("Target", f"{display_name(t.label)}{tid}  ·  {t.conf * 100:.0f}%", dot=th.class_color(t.label))
        else:
            row("Target", "searching", th.muted)
        counts = Counter(d.label for d in s.detections)
        if counts:
            parts = [f"{n} {display_name(k).lower()}" for k, n in counts.most_common(3)]
            row("Detected", "  ·  ".join(parts))
        else:
            row("Detected", "no palm in view", th.muted)

        # sparkline
        y += px(4)
        self._sparkline(img, (ix0, y, ix1, y0 + h - pad), s)

    def _card_rect(
        self, n_grades: int, weight_row: bool = False, size_tiles: bool = False
    ) -> tuple[int, int, int, int]:
        x0, y0 = self.margin, self.margin + self.px(452 + 14)
        h = 158 + 34 * n_grades + (36 if weight_row else 0) + (98 if size_tiles else 0)
        return x0, y0, x0 + self.px(400), y0 + self.px(h)

    def _ripeness_card(
        self,
        img,
        counts: dict[str, int],
        total_kg: float | None = None,
        sizes: list[tuple[str, int, str]] | None = None,
    ):
        """Bunches counted per ripeness grade (a bar per grade), the total, the estimated weight and the sizes."""
        th, px, T = self.theme, self.px, self.text
        x0, y0, x1, y1 = self.card
        fill_rounded(img, self.card, th.panel, 0.74, radius=px(20))
        stroke_rounded(img, self.card, th.panel_edge, 1, radius=px(20))
        pad = px(22)
        ix0, ix1 = x0 + pad, x1 - pad

        y = y0 + pad
        cv2.circle(img, (ix0 + px(6), y + px(11)), px(6), th.grade_color("ripe"), -1, AA)
        T.draw(img, "FFB RIPENESS", (ix0 + px(22), y + px(11)), px(22), th.text, "bold", anchor="lm", tracking=0.05)
        y += px(32)
        T.draw(img, "bunches counted  ·  YOLO26-cls", (ix0, y), px(15), th.muted, "regular")
        y += px(26)
        cv2.line(img, (ix0, y), (ix1, y), th.panel_edge, 1, AA)
        y += px(16)

        top = max(counts.values(), default=0) or 1
        bx0, bx1 = ix0 + px(140), ix1 - px(48)
        for grade, n in counts.items():
            cy = y + px(15)
            col = th.grade_color(grade)
            cv2.circle(img, (ix0 + px(6), cy), px(6), col, -1, AA)
            T.draw(img, grade_name(grade), (ix0 + px(20), cy), px(16), th.text, "medium", anchor="lm")
            fill_rounded(img, (bx0, cy - px(5), bx1, cy + px(5)), th.text, 0.08, radius=px(5))
            if n:
                bar = max(px(10), int((bx1 - bx0) * n / top))
                fill_rounded(img, (bx0, cy - px(5), bx0 + bar, cy + px(5)), col, 0.95, radius=px(5))
            T.draw(img, str(n), (ix1, cy), px(18), th.text if n else th.muted, "bold", anchor="rm")
            y += px(34)

        y += px(6)
        cv2.line(img, (ix0, y), (ix1, y), th.panel_edge, 1, AA)
        y += px(20)
        T.draw(img, "Total bunches", (ix0, y), px(16), th.muted, "regular", anchor="lm")
        T.draw(img, str(sum(counts.values())), (ix1, y), px(20), th.text, "bold", anchor="rm")
        if total_kg is not None:
            y += px(36)
            T.draw(img, "Est. total weight", (ix0, y), px(16), th.muted, "regular", anchor="lm")
            T.draw(img, f"~ {total_kg:,.0f} kg", (ix1, y), px(20), th.grade_color("ripe"), "bold", anchor="rm")
        if sizes:
            y += px(26)
            cv2.line(img, (ix0, y), (ix1, y), th.panel_edge, 1, AA)
            self._size_tiles(img, (ix0, y + px(14), ix1, y + px(86)), sizes)

    def _size_tiles(self, img, rect, sizes: list[tuple[str, int, str]]):
        """One tile per size class: name, number of bunches and the weight range it stands for."""
        th, px, T = self.theme, self.px, self.text
        x0, y0, x1, y1 = rect
        gap = px(8)
        w = (x1 - x0 - gap * (len(sizes) - 1)) / len(sizes)
        for i, (name, n, kg_range) in enumerate(sizes):
            tx0 = int(x0 + i * (w + gap))
            tx1, cx = int(tx0 + w), int(tx0 + w / 2)
            fill_rounded(img, (tx0, y0, tx1, y1), th.text, 0.06, radius=px(10))
            T.draw(img, name.upper(), (cx, y0 + px(14)), px(11), th.muted, "bold", anchor="mm", tracking=0.08)
            T.draw(img, str(n), (cx, y0 + px(37)), px(22), th.text if n else th.muted, "bold", anchor="mm")
            T.draw(img, kg_range, (cx, y1 - px(12)), px(11), th.muted, "regular", anchor="mm")

    def _sparkline(self, img, rect, s: HudState):
        th, px = self.theme, self.px
        x0, y0, x1, y1 = rect
        fill_rounded(img, rect, th.text, 0.05, radius=px(12))
        self.text.draw(
            img,
            f"LAST {s.history.seconds:.0f} s",
            (x0 + px(12), y0 + px(16)),
            px(12),
            th.muted,
            "bold",
            anchor="lm",
            tracking=0.12,
        )
        lx = x1 - px(12)
        for name, col in (("H", th.horizontal), ("V", th.vertical)):
            box = self.text.draw(img, name, (lx, y0 + px(16)), px(13), th.text, "bold", anchor="rm")
            cv2.circle(img, (box[0] - px(8), y0 + px(16)), px(4), col, -1, AA)
            lx = box[0] - px(24)
        gx0, gx1, gy0, gy1 = x0 + px(12), x1 - px(12), y0 + px(32), y1 - px(10)
        pts = list(s.history.points)
        vals = [abs(v) for _, a, b in pts for v in (a, b) if v is not None]
        m = max([10.0] + vals) * 1.15
        t_end = s.t
        t_start = t_end - s.history.seconds

        def to_xy(t, v):
            return (
                int(gx0 + (t - t_start) / s.history.seconds * (gx1 - gx0)),
                int((gy0 + gy1) / 2 - v / m * (gy1 - gy0) / 2),
            )

        dashed_line(img, (gx0, (gy0 + gy1) // 2), (gx1, (gy0 + gy1) // 2), th.panel_edge, 1, px(6), px(5))
        for idx, col in ((2, th.horizontal), (1, th.vertical)):
            run = []
            for p in pts + [(None, None, None)]:
                if p[0] is None or p[idx] is None:
                    if len(run) > 1:
                        cv2.polylines(img, [np.array(run, np.int32)], False, col, px(2.2), AA)
                    run = []
                else:
                    run.append(to_xy(p[0], p[idx]))

    def _status(self, img, s: HudState):
        th, px = self.theme, self.px
        state = {
            "locked": ("PALM DETECTED", th.ok),
            "holding": ("TRACKING  ·  HOLD", th.hold),
            "searching": ("SEARCHING", th.idle),
        }[s.target_state]
        if s.target_state == "searching" and s.detections:
            state = ("PALM DETECTED", th.ok)
        label, col = state
        mins, secs = divmod(s.t, 60)
        sub = f"{int(mins):02d}:{secs:04.1f}  ·  frame {s.frame_index}"
        size, sub_size = px(17), px(14)
        tw, tht = self.text.size(label, size, "bold", tracking=0.08)
        sw, sht = self.text.size(sub, sub_size, "medium")
        w = max(tw + px(40), sw) + px(40)
        h = tht + sht + px(40)
        x1 = self.W - self.margin
        x0, y0 = x1 - w, self.margin
        fill_rounded(img, (x0, y0, x1, y0 + h), th.panel, 0.78, radius=px(16))
        stroke_rounded(img, (x0, y0, x1, y0 + h), th.panel_edge, 1, radius=px(16))
        cxy = (x0 + px(26), y0 + px(16) + tht // 2)
        r = px(12)
        roi = img[cxy[1] - r : cxy[1] + r + 1, cxy[0] - r : cxy[0] + r + 1]
        glow = roi.copy()
        cv2.circle(glow, (r, r), r, col, -1, AA)
        cv2.addWeighted(glow, 0.3, roi, 0.7, 0, dst=roi)
        cv2.circle(img, cxy, px(5), col, -1, AA)
        self.text.draw(img, label, (x0 + px(44), cxy[1]), size, th.text, "bold", anchor="lm", tracking=0.08)
        self.text.draw(img, sub, (x0 + px(20), y0 + h - px(14)), sub_size, th.muted, "medium", anchor="lb")


class _Glow:
    """Draw on a copy of a small region and blend it back - cheap translucent effects."""

    def __init__(self, img, rect, pad: int, alpha: float):
        H, W = img.shape[:2]
        x0, y0, x1, y1 = rect
        self.x0, self.y0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        self.x1, self.y1 = min(W, int(x1) + pad + 1), min(H, int(y1) + pad + 1)
        self.img, self.alpha = img, alpha

    def __enter__(self):
        self.roi = self.img[self.y0 : self.y1, self.x0 : self.x1]
        self.layer = self.roi.copy()
        return self

    def local(self, rect):
        x0, y0, x1, y1 = rect
        return x0 - self.x0, y0 - self.y0, x1 - self.x0, y1 - self.y0

    def local_pt(self, x, y):
        return int(x - self.x0), int(y - self.y0)

    def __exit__(self, *exc):
        if self.roi.size:
            cv2.addWeighted(self.layer, self.alpha, self.roi, 1 - self.alpha, 0, dst=self.roi)


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _side(v: float | None, pos: str, neg: str, zero: str) -> str:
    if v is None:
        return "no target"
    if abs(v) < 0.5:
        return zero
    return pos if v > 0 else neg
