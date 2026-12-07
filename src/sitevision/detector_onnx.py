"""ONNX YOLO detector: no torch required.

Runs YOLO11/YOLOv8 ONNX exports (output [1, 84, 8400]) with ONNX Runtime
on CPU. This is the deployment path for machines without a GPU stack:
one 11 MB model file, letterbox preprocessing, NumPy NMS.
"""
from __future__ import annotations

import numpy as np

from .config import COCO_CLASSES
from .geometry import iou
from .tracker import Detection

COCO_NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
              "truck", "boat", "traffic light", "fire hydrant", "stop sign",
              "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
              "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
              "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
              "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
              "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
              "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
              "couch", "potted plant", "bed", "dining table", "toilet", "tv",
              "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
              "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
              "scissors", "teddy bear", "hair drier", "toothbrush"]


def letterbox(frame: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, float, float]:
    """Resize with padding to size x size. Returns (image, scale, pad_x, pad_y)."""
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    # Nearest-neighbor resize via NumPy indexing keeps this dependency-free;
    # OpenCV is used when available for quality.
    try:
        import cv2
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        ys = (np.linspace(0, h - 1, nh)).astype(int)
        xs = (np.linspace(0, w - 1, nw)).astype(int)
        resized = frame[ys][:, xs]
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) / 2.0, (size - nh) / 2.0
    canvas[int(pad_y):int(pad_y) + nh, int(pad_x):int(pad_x) + nw] = resized
    return canvas, scale, pad_x, pad_y


def _containment(a, b) -> float:
    """Intersection over the smaller box area. Catches tile-truncated
    duplicates whose IoU with the full box stays low."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def nms(detections: list[Detection], iou_threshold: float = 0.45,
        containment_threshold: float | None = 0.6) -> list[Detection]:
    """Greedy NMS. Containment suppression (intersection over the smaller
    box) merges tile-truncated duplicates, but in a single-pass decode it
    can also suppress a real second person standing inside another's box
    (a carried child in front of an adult). Pass containment_threshold=None
    for IoU-only behaviour; tile merging keeps containment enabled."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        duplicate = False
        for k in kept:
            if det.class_name != k.class_name:
                continue
            if iou(det.bbox, k.bbox) >= iou_threshold:
                duplicate = True
                break
            if containment_threshold is not None and \
                    _containment(det.bbox, k.bbox) >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def _validate_output_shape(output: np.ndarray) -> None:
    """Reject outputs this decoder cannot interpret, with the real cause.

    Expected: [1, 4 + num_classes, num_predictions] from a standard
    YOLO11/YOLOv8 COCO export (num_classes=80, e.g. [1, 84, 8400]).
    End-to-end exports ([1, 300, 6]), custom class counts, or transposed
    tensors would otherwise decode into garbage boxes or crash deep in
    class indexing.
    """
    shape = getattr(output, "shape", None)
    if shape is None or len(shape) != 3 or shape[0] != 1:
        raise ValueError(
            f"unsupported ONNX output shape {shape}: expected "
            f"[1, 84, num_predictions] from a standard YOLO COCO export")
    num_classes = shape[1] - 4
    if num_classes != len(COCO_NAMES):
        raise ValueError(
            f"unsupported ONNX output shape {shape}: expected 4 + "
            f"{len(COCO_NAMES)} class rows (COCO), got {shape[1]} rows. "
            f"Re-export without end-to-end NMS and with COCO classes, "
            f"or use the Ultralytics path for custom models.")


def decode_output(output: np.ndarray, orig_w: int, orig_h: int, scale: float,
                  pad_x: float, pad_y: float, classes: list[str],
                  confidence: float) -> list[Detection]:
    """Decode [84, 8400] YOLO output to normalized detections."""
    _validate_output_shape(output)
    if orig_w <= 0 or orig_h <= 0 or scale <= 0:
        raise ValueError("orig_w, orig_h and scale must be positive")
    preds = output[0].T  # [8400, 84]
    wanted = {COCO_CLASSES[c] for c in classes}
    detections: list[Detection] = []
    scores_all = preds[:, 4:]
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(preds)), class_ids]
    for i in np.where(scores >= confidence)[0]:
        cls_id = int(class_ids[i])
        if cls_id not in wanted:
            continue
        cx, cy, w, h = [float(v) for v in preds[i, :4]]
        x1 = (cx - w / 2 - pad_x) / scale / orig_w
        y1 = (cy - h / 2 - pad_y) / scale / orig_h
        x2 = (cx + w / 2 - pad_x) / scale / orig_w
        y2 = (cy + h / 2 - pad_y) / scale / orig_h
        bbox = (max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        detections.append(Detection(COCO_NAMES[cls_id], bbox, float(scores[i])))
    # Single-pass decode: IoU-only NMS. Containment suppression belongs
    # to tile merging, where truncated duplicates actually occur.
    return nms(detections, containment_threshold=None)


class OnnxYoloDetector:
    def __init__(self, model_path: str, classes: list[str] | None = None,
                 confidence: float = 0.35, imgsz: int = 640, tiles: int = 1):
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # Validate the model contract at construction, not mid-stream:
        # a fixed input size must match imgsz, and a static output row
        # count must be the COCO layout decode_output expects. Dynamic
        # axes (strings/None in the shape) are left to decode-time checks.
        input_shape = self.session.get_inputs()[0].shape
        if len(input_shape) == 4:
            fixed = [d for d in input_shape[2:] if isinstance(d, int)]
            if fixed and any(d != imgsz for d in fixed):
                raise ValueError(
                    f"ONNX model input is fixed at {input_shape[2]}x{input_shape[3]} "
                    f"but imgsz={imgsz}; pass imgsz={fixed[0]} or re-export the model")
        output_shape = self.session.get_outputs()[0].shape
        if len(output_shape) == 3 and isinstance(output_shape[1], int) \
                and output_shape[1] != 4 + len(COCO_NAMES):
            raise ValueError(
                f"unsupported ONNX output shape {output_shape}: expected "
                f"[1, 84, num_predictions] from a standard YOLO COCO export")
        self.classes = classes or ["person", "car", "motorcycle", "bus", "truck"]
        self.confidence = confidence
        self.imgsz = imgsz
        # tiles=2 runs a 2x2 overlapping grid plus the full frame. Small
        # distant objects become detectable; cost is ~5x inference time.
        self.tiles = tiles

    def _detect_single(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(frame, self.imgsz)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: blob})[0]
        return decode_output(output, w, h, scale, pad_x, pad_y, self.classes, self.confidence)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.tiles <= 1:
            return self._detect_single(frame)
        return run_tiled(self._detect_single, frame, tiles=self.tiles)


def tile_crops(frame: np.ndarray, tiles: int = 2):
    """Full frame plus an overlapping tile grid.

    Returns [(crop, (x0, y0, x1, y1)), ...] with the full frame first.
    Shared by the sequential ONNX path and the batched GPU path so both
    measure identical tiling geometry.
    """
    h, w = frame.shape[:2]
    crops = [(frame, (0, 0, w, h))]
    overlap = 0.2
    tile_w = w / tiles
    tile_h = h / tiles
    for ty in range(tiles):
        for tx in range(tiles):
            x0 = max(0, int(tx * tile_w - overlap * tile_w / 2))
            y0 = max(0, int(ty * tile_h - overlap * tile_h / 2))
            x1 = min(w, int((tx + 1) * tile_w + overlap * tile_w / 2))
            y1 = min(h, int((ty + 1) * tile_h + overlap * tile_h / 2))
            crops.append((frame[y0:y1, x0:x1], (x0, y0, x1, y1)))
    return crops


def merge_tile_results(per_crop_dets, crop_boxes, frame_w: int, frame_h: int) -> list[Detection]:
    """Map per-crop normalized detections back to full-frame coordinates
    and merge duplicates with containment-aware NMS."""
    all_dets: list[Detection] = []
    for dets, (x0, y0, x1, y1) in zip(per_crop_dets, crop_boxes):
        for det in dets:
            bx1, by1, bx2, by2 = det.bbox
            mapped = ((x0 + bx1 * (x1 - x0)) / frame_w, (y0 + by1 * (y1 - y0)) / frame_h,
                      (x0 + bx2 * (x1 - x0)) / frame_w, (y0 + by2 * (y1 - y0)) / frame_h)
            all_dets.append(Detection(det.class_name, mapped, det.confidence))
    return nms(all_dets, iou_threshold=0.30, containment_threshold=0.5)


def run_tiled(detect_single, frame: np.ndarray, tiles: int = 2) -> list[Detection]:
    """Sequential tiled inference: one detector call per crop."""
    h, w = frame.shape[:2]
    crops = tile_crops(frame, tiles=tiles)
    per_crop = [detect_single(crop) for crop, _ in crops]
    return merge_tile_results(per_crop, [box for _, box in crops], w, h)


def run_tiled_batched(detect_batch, frame: np.ndarray, tiles: int = 2) -> list[Detection]:
    """Batched tiled inference: all crops in one detector call.

    On GPU this replaces 5 sequential forward passes with one batched
    pass, which keeps small models from being launch-overhead bound.
    """
    h, w = frame.shape[:2]
    crops = tile_crops(frame, tiles=tiles)
    per_crop = detect_batch([crop for crop, _ in crops])
    return merge_tile_results(per_crop, [box for _, box in crops], w, h)
