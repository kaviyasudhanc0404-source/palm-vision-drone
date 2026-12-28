"""Pinhole camera model: converts pixel positions into viewing angles.

Conventions
-----------
* Image axes: x to the right, y down, origin at the top-left pixel.
* Camera axes: x right, y down, z forward (optical axis).
* ``pitch``: camera / gimbal tilt in degrees. 0 = level, + = tilted up, - = tilted down.
* Vertical angle (elevation): angle of a ray above (+) or below (-) the horizon.
  It already includes the camera pitch, so a camera that is tilted up by 30 deg sees
  the image centre at +30 deg.
* Horizontal angle (azimuth): angle of a ray right (+) or left (-) of the camera heading.

Roll is assumed to be zero (a gimbal-stabilised camera keeps the horizon level).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    dfov_deg: float = 82.0  # diagonal field of view of the recording mode

    @property
    def focal_px(self) -> float:
        half_diag = math.hypot(self.width, self.height) / 2
        return half_diag / math.tan(math.radians(self.dfov_deg) / 2)

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2

    @property
    def hfov_deg(self) -> float:
        return 2 * math.degrees(math.atan(self.width / 2 / self.focal_px))

    @property
    def vfov_deg(self) -> float:
        return 2 * math.degrees(math.atan(self.height / 2 / self.focal_px))

    def resized(self, width: int, height: int) -> CameraModel:
        """Same lens, different pixel grid (the focal length scales with the diagonal)."""
        return CameraModel(width, height, self.dfov_deg)

    def angles(self, x: float, y: float, pitch_deg: float = 0.0) -> tuple[float, float]:
        """(vertical, horizontal) angle in degrees of the ray through pixel (x, y)."""
        f = self.focal_px
        dx, dy = (x - self.cx) / f, (y - self.cy) / f
        p = math.radians(pitch_deg)
        up = -dy * math.cos(p) + math.sin(p)
        forward = dy * math.sin(p) + math.cos(p)
        vertical = math.atan2(up, math.hypot(forward, dx))
        horizontal = math.atan2(dx, forward)
        return math.degrees(vertical), math.degrees(horizontal)

    def row_of_elevation(self, elevation_deg: float, pitch_deg: float = 0.0) -> float | None:
        """Image row on the centre column that is seen at the given vertical angle.

        Returns None when the elevation lies behind the camera (more than ~89 deg away).
        """
        d = math.radians(elevation_deg - pitch_deg)
        if abs(d) >= math.radians(89):
            return None
        return self.cy - self.focal_px * math.tan(d)

    def horizon_row(self, pitch_deg: float) -> float | None:
        """Image row of the horizon (vertical angle 0)."""
        return self.row_of_elevation(0.0, pitch_deg)

    def column_of_azimuth(self, azimuth_deg: float) -> float | None:
        """Image column of a horizontal angle for a level camera (used for the X scale)."""
        if abs(azimuth_deg) >= 89:
            return None
        return self.cx + self.focal_px * math.tan(math.radians(azimuth_deg))
