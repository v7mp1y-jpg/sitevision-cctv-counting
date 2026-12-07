"""Detector layer: YOLO via Ultralytics, with ByteTrack IDs when available.

Imported lazily so the core library and tests run without torch.
Coordinates are normalized to [0, 1] to match the counting engine.
"""
from __future__ import annotations

from .config import COCO_CLASSES
from .tracker import Detection


class YoloDetector:
    def __init__(self, weights: str = "yolo11n.pt", classes: list[str] | None = None,
                 confidence: float = 0.35, imgsz: int = 640, device: str | None = None,
                 use_tracking: bool = True, tiles: int = 1, half: bool = False):
        from ultralytics import YOLO  # lazy: heavy dependency

        self.model = YOLO(weights)
        self.classes = classes or ["person", "car", "motorcycle", "bus", "truck"]
        self.class_ids = [COCO_CLASSES[c] for c in self.classes]
        self.id_to_name = {v: k for k, v in COCO_CLASSES.items()}
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device
        self.use_tracking = use_tracking
        self.tiles = tiles
        # half=True enables FP16. Leave off on Pascal GPUs (GTX 1060/1070/
        # 1080, cc 6.1): FP16 runs at 1:64 of FP32 there, so FP32 is faster.
        self.half = half

    def detect(self, frame) -> list[Detection]:
        if self.tiles > 1:
            from .detector_onnx import run_tiled_batched
            # All crops go through one batched forward pass; tracking IDs
            # come from the pipeline tracker after merging.
            return run_tiled_batched(self._detect_batch, frame, tiles=self.tiles)
        return self._detect_single(frame)

    def _parse_result(self, result, w: int, h: int) -> list[Detection]:
        detections: list[Detection] = []
        if result.boxes is None or len(result.boxes) == 0:
            return detections
        ids = result.boxes.id
        for i in range(len(result.boxes)):
            x1, y1, x2, y2 = [float(v) for v in result.boxes.xyxy[i].tolist()]
            cls_id = int(result.boxes.cls[i].item())
            conf = float(result.boxes.conf[i].item())
            track_id = int(ids[i].item()) if ids is not None else None
            # Clamp to normalized [0, 1] like the ONNX path: YOLO boxes
            # can extend slightly past the frame, and the counting
            # geometry assumes normalized space.
            bbox = (max(0.0, x1 / w), max(0.0, y1 / h),
                    min(1.0, x2 / w), min(1.0, y2 / h))
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            detections.append(Detection(
                class_name=self.id_to_name.get(cls_id, str(cls_id)),
                bbox=bbox,
                confidence=conf, track_id=track_id))
        return detections

    def _detect_batch(self, frames) -> list[list[Detection]]:
        results = self.model.predict(frames, classes=self.class_ids,
                                     conf=self.confidence, imgsz=self.imgsz,
                                     device=self.device, half=self.half,
                                     verbose=False)
        return [self._parse_result(result, frame.shape[1], frame.shape[0])
                for result, frame in zip(results, frames)]

    def _detect_single(self, frame) -> list[Detection]:
        h, w = frame.shape[:2]
        if self.use_tracking:
            results = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                       classes=self.class_ids, conf=self.confidence,
                                       imgsz=self.imgsz, device=self.device,
                                       half=self.half, verbose=False)
        else:
            results = self.model.predict(frame, classes=self.class_ids,
                                         conf=self.confidence, imgsz=self.imgsz,
                                         device=self.device, half=self.half,
                                         verbose=False)
        return self._parse_result(results[0], w, h)
