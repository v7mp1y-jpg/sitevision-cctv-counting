"""FPS benchmark: how fast SiteVision processes video on this machine.

FPS (frames per second) is the speed number buyers ask for first.
A 24fps camera needs processing at or above 24 FPS to keep up live.
Below that, the system still works on recorded video, just slower
than real time, or live with frame skipping.

Usage on Vampy's laptop (GPU path):
    pip install ultralytics opencv-python
    PYTHONPATH=src python -m sitevision.benchmark --source data/kl_street.mp4 --device 0

Usage anywhere (ONNX CPU path):
    pip install onnxruntime opencv-python-headless
    PYTHONPATH=src python -m sitevision.benchmark --source data/kl_street.mp4 --onnx data/yolo11n.onnx

Writes reports/fps_benchmark.json with mean/p50/p95 frame times.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .evaluate import fps_report

# A source that opens but yields no frames (truncated file, wrong codec)
# must error out, not seek-and-retry forever.
MAX_CONSECUTIVE_READ_FAILURES = 30


def device_label_for(device: str, tiled: bool = False) -> str:
    kind = "CPU" if str(device).strip().lower() == "cpu" else f"GPU {device}"
    return f"{kind} (Ultralytics)" + (" tiled 2x2 batched" if tiled else "")


def collect_frame_times(cap, detect, frames: int, warmup: int,
                        max_failures: int = MAX_CONSECUTIVE_READ_FAILURES) -> list[float]:
    """Measure detect() latency over `frames` frames after warmup.

    Loops the video by seeking to frame 0 at end-of-stream. Raises
    RuntimeError after `max_failures` consecutive failed reads so an
    empty or corrupt source cannot hang the benchmark.
    """
    import cv2

    times: list[float] = []
    idx = 0
    failures = 0
    while len(times) < frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            failures += 1
            if failures > max_failures:
                raise RuntimeError(
                    f"video source yielded no readable frames after "
                    f"{max_failures} retries; the file may be empty or corrupt")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        failures = 0
        t0 = time.perf_counter()
        detect(frame)
        ms = (time.perf_counter() - t0) * 1000.0
        if idx >= warmup:
            times.append(ms)
        idx += 1
    return times


def main() -> None:
    parser = argparse.ArgumentParser(prog="sitevision-benchmark")
    parser.add_argument("--source", required=True, help="video file to benchmark on")
    parser.add_argument("--device", default="0", help="GPU index (0) or cpu, for the Ultralytics path")
    parser.add_argument("--onnx", default=None, help="path to YOLO ONNX model; uses CPU ONNX path")
    parser.add_argument("--frames", type=int, default=120, help="frames to measure after warmup")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--tiled", action="store_true", help="benchmark tiled inference (GPU path batches all crops)")
    parser.add_argument("--imgsz", type=int, default=640, help="inference image size (try 512 for speed)")
    parser.add_argument("--half", action="store_true",
                        help="FP16 inference; slower on Pascal GPUs (GTX 10xx), faster on RTX/Turing+")
    parser.add_argument("--out", default="reports/fps_benchmark.json")
    args = parser.parse_args()

    if not 160 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 160 and 2048")
    if not 1 <= args.frames <= 100_000 or not 0 <= args.warmup <= 10_000:
        parser.error("--frames must be 1..100000 and --warmup 0..10000")

    import cv2

    if args.onnx:
        from .detector_onnx import OnnxYoloDetector
        # The bundled ONNX model has a fixed 640x640 input; --imgsz applies
        # to the GPU path only.
        if args.imgsz != 640:
            print("Note: ONNX model input is fixed at 640; ignoring --imgsz.")
            args.imgsz = 640
        detector = OnnxYoloDetector(args.onnx, classes=["person", "car", "motorcycle", "bus", "truck"],
                                    imgsz=args.imgsz, tiles=2 if args.tiled else 1)
        device_label = "CPU (ONNX Runtime)" + (" tiled 2x2" if args.tiled else "")
        detect = detector.detect
    else:
        from .detector import YoloDetector
        detector = YoloDetector(device=args.device, imgsz=args.imgsz, half=args.half,
                                tiles=2 if args.tiled else 1)
        device_label = device_label_for(args.device, tiled=args.tiled)
        detect = detector.detect

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {args.source}")
    try:
        times = collect_frame_times(cap, detect, args.frames, args.warmup)
    finally:
        cap.release()
    report = fps_report(times, device=device_label, imgsz=args.imgsz)
    report["source"] = args.source
    report["warmup_frames"] = args.warmup
    report["tiled"] = args.tiled
    report["half_precision"] = args.half if not args.onnx else False
    report["realtime_24fps"] = report["fps_mean"] >= 24
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved to {out}. Send this file back and it goes into the README table.")


if __name__ == "__main__":
    main()
