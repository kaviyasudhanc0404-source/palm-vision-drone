# Angle geometry

How a pixel in the video becomes a **vertical** and a **horizontal** angle.

## 1. Camera model

A pinhole camera with the principal point in the image centre `(cx, cy)`. The focal length in
pixels follows from the diagonal field of view (DFOV) of the recording mode:

```
f = (sqrt(W² + H²) / 2) / tan(DFOV / 2)
```

`--dfov` defaults to 82° (typical for DJI Mini / Air wide cameras). Use the value from the drone's
spec sheet for the resolution you record in; a wrong DFOV scales every angle.

## 2. Ray through a pixel

For a pixel `(x, y)` the viewing ray in camera coordinates (x right, y down, z forward) is

```
d = ((x - cx) / f,  (y - cy) / f,  1)
```

## 3. Camera tilt

The camera is tilted by the gimbal pitch `p` (0 = level, + up, - down). Rotating the ray into a
level world frame:

```
up      = -dy·cos(p) + sin(p)
forward =  dy·sin(p) + cos(p)
right   =  dx
```

## 4. Angles

```
vertical   = atan2(up, sqrt(forward² + right²))   0 = horizon, + above, - below, ±90 = straight up/down
horizontal = atan2(right, forward)                 0 = camera heading, + right, - left
```

Consequences that the unit tests (`tests/test_geometry.py`) check:

| situation | vertical angle |
|---|---|
| level camera, target in the image centre | 0° |
| camera tilted up 30°, target in the image centre | +30° |
| camera tilted down 20°, target in the image centre | −20° |
| camera pointing straight up | +90° |
| level camera, target on the top edge | +VFOV / 2 |

## 5. Where the tilt comes from

The pixels alone cannot tell how much the camera is tilted. A frame from a camera that looks up at
a tree is nearly identical to one from a camera that is level and higher up. The tilt therefore
comes from the drone:

| source | how |
|---|---|
| DJI `.SRT` subtitle file | written next to the video when *Video Caption* is on; picked up automatically (`gb_pitch`) |
| flight-log CSV | `--telemetry flight.csv` (Airdata, DJI Fly log export); time / pitch columns are detected |
| fixed value | `--camera-pitch 25` when the gimbal angle was constant |
| none | treated as level (0°): the angles are then relative to the camera axis |

The HUD always shows which source is used (`SRT`, `CSV` or `FIXED`).

## 6. Assumptions

* **No roll.** A gimbal keeps the horizon level, so the horizon is a horizontal line in the image.
* **No lens distortion.** Drone cameras correct distortion in-camera for video; for raw fisheye
  footage, undistort first.
* The **target point** is the centre of the target box (`--target-point top|bottom` for the crown
  or the base of the trunk).

## 7. What the HUD draws

* **Y axis**: the vertical scale on the right edge. Its ticks sit on the real image rows of those
  elevations, so 0° lines up with the dashed horizon line.
* **X axis**: the horizontal scale at the bottom.
* **Target legs**: a violet horizontal leg from the camera axis along the horizon to the target
  column, and a cyan vertical leg from the horizon up or down to the target.
* **Crosshair**: the optical axis (image centre). With a level camera it lies on the horizon.
