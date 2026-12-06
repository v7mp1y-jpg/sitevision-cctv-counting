"""Video pipeline: frames -> detections -> tracks -> events -> outputs.

Works with any detector exposing detect(frame) -> list[Detection].
The demo and tests use scripted detections, so the full counting path
is verified without model weights.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from .config import SiteConfig
from .counting import CountingEngine
from .evaluate import fps_report
from .tracker import Detection, IoUTracker

# Frames larger than 8K are treated as hostile or corrupt input.
MAX_FRAME_PIXELS = 7680 * 4320


def redact_source(source) -> str:
    """Mask credentials in a stream URL before it reaches logs or errors.

    RTSP URLs commonly embed user:password@. The raw value must never be
    printed, raised, or written to a report.
    """
    text = str(source)
    return re.sub(r"(://)[^/@\s]+@", r"\1***@", text)


class Pipeline:
    def __init__(self, config: SiteConfig, fps: float = 25.0):
        self.config = config
        self.fps = fps
        self.tracker = IoUTracker()
        self.engine = CountingEngine(config, fps=fps)
        self.frame_times_ms: list[float] = []

    def process_detections(self, frame_idx: int, detections: list[Detection]):
        start = time.perf_counter()
        kept = [d for d in detections
                if d.class_name in self.config.classes
                and d.confidence >= self.config.confidence_threshold]
        tracks = self.tracker.update(kept)
        events = self.engine.process_frame(frame_idx, tracks)
        self.frame_times_ms.append((time.perf_counter() - start) * 1000.0)
        return tracks, events

    def run_video(self, source: str, detector, out_video: str | None = None,
                  max_frames: int | None = None) -> dict:
        import cv2  # capture layer

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"could not open video source: {redact_source(source)}")
        fps = cap.get(cv2.CAP_PROP_FPS) or self.fps
        self.engine.fps = float(fps)
        writer = None
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
                    raise RuntimeError("frame exceeds maximum supported resolution (8K)")
                if max_frames is not None and frame_idx >= max_frames:
                    break
                detections = detector.detect(frame)
                tracks, _ = self.process_detections(frame_idx, detections)
                if out_video:
                    annotated = annotate_frame(frame, tracks, self.config, self.engine)
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            out_video, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
                    writer.write(annotated)
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        return self.report()

    def report(self, device: str = "pipeline-only", imgsz: int = 640) -> dict:
        summary = self.engine.summary()
        if self.frame_times_ms:
            summary["timing"] = fps_report(self.frame_times_ms, device, imgsz)
        summary["dwell_seconds"] = {str(k): v for k, v in self.engine.dwell_seconds.items()}
        return summary

    def export(self, out_dir: str | Path) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.engine.log.to_csv(out / "events.csv")
        self.engine.log.to_sqlite(out / "events.db")
        return {"events_csv": str(out / "events.csv"), "events_db": str(out / "events.db")}


def annotate_frame(frame, tracks, config: SiteConfig, engine: CountingEngine):
    import cv2

    h, w = frame.shape[:2]
    out = frame.copy()
    for zone in config.zones:
        pts = [(int(x * w), int(y * h)) for x, y in zone.polygon]
        for i in range(len(pts)):
            cv2.line(out, pts[i], pts[(i + 1) % len(pts)], (0, 180, 255), 2)
        cv2.putText(out, f"{zone.name}: {engine.occupancy.get(zone.name, 0)}",
                    pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
    for line in config.lines:
        cv2.line(out, (int(line.a[0] * w), int(line.a[1] * h)),
                 (int(line.b[0] * w), int(line.b[1] * h)), (255, 80, 80), 2)
        cv2.putText(out, line.name, (int(line.a[0] * w), int(line.a[1] * h) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 80), 2)
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 220, 120), 2)
        cv2.putText(out, f"{track.class_name} #{track.track_id} {track.confidence:.2f}",
                    (int(x1 * w), max(14, int(y1 * h) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 120), 1)
    totals = engine.summary()["totals"]
    cv2.putText(out, f"IN {totals['IN']}  OUT {totals['OUT']}", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out
