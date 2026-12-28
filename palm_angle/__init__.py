"""Oil palm detection (YOLO26), camera-to-palm angles, FFB ripeness grading and bunch weight estimate for side-view drone video."""

from .geometry import CameraModel
from .telemetry import PitchSource, load_pitch_source

__version__ = "1.2.0"
__all__ = ["CameraModel", "PitchSource", "load_pitch_source", "__version__"]
