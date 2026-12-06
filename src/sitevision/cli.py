"""Command line entry point.

    python -m sitevision.cli --source clip.mp4 --config configs/retail.json --out outputs/run1
    python -m sitevision.cli --source 0 --config configs/retail.json --out outputs/live
    python -m sitevision.cli --source rtsp://... --config configs/parking.json --out outputs/rtsp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .detector import YoloDetector
from .pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="sitevision")
    parser.add_argument("--source", required=True, help="video file, webcam index, or RTSP URL")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="outputs/run")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="cuda, cpu, or omit for auto")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-annotated", action="store_true")
    args = parser.parse_args()

    if not 160 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 160 and 2048")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1")
    # Model weights execute code when loaded by the ML runtime. Only
    # accept a local file or an official model name, never a remote URL.
    if "://" in args.weights:
        parser.error("--weights must be a local .pt file or an official model name, not a URL")

    config = load_config(args.config)
    detector = YoloDetector(weights=args.weights, classes=config.classes,
                            confidence=config.confidence_threshold,
                            imgsz=args.imgsz, device=args.device)
    source = int(args.source) if args.source.isdigit() else args.source
    pipeline = Pipeline(config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = pipeline.run_video(
        source, detector,
        out_video=None if args.no_annotated else str(out_dir / "annotated.mp4"),
        max_frames=args.max_frames)
    exports = pipeline.export(out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"totals": report["totals"], "events": report["total_events"],
                      "review_queue": report["review_queue_size"], **exports}, indent=2))


if __name__ == "__main__":
    main()
