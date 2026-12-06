"""SiteVision: CCTV people/vehicle counting and zone alerts.

Core logic (geometry, counting, events, evaluation) depends only on NumPy
so it can be tested without a camera, a GPU, or model weights. YOLO and
OpenCV live in the detector/capture layer.
"""
from .geometry import point_in_polygon, side_of_line, segments_cross
from .config import SiteConfig, Zone, CountingLine, load_config
from .counting import CountingEngine, TrackState
from .events import EventLog, Event
from .evaluate import evaluate_counts

__all__ = [
    "point_in_polygon", "side_of_line", "segments_cross",
    "SiteConfig", "Zone", "CountingLine", "load_config",
    "CountingEngine", "TrackState", "EventLog", "Event",
    "evaluate_counts",
]
__version__ = "0.1.0"
