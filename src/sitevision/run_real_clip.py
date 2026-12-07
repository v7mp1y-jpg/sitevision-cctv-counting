"""Run SiteVision on a real clip and evaluate against manual counts.

Clip: Pexels 15007806, Kuala Lumpur plaza, 22s, 1280x720, 24fps.
Manual frame counts from independent visual counting of sampled frames
(distant small figures included; expect nano-model misses there).
Manual walkway crossings counted by inspecting 1fps frames: one adult
carrying a child walks away through the central walkway line. No
toward-camera crossings inside the line segment.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import load_config
from .detector_onnx import OnnxYoloDetector
from .evaluate import evaluate_counts, fps_report
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
MANUAL_FRAME_COUNTS = {"f_002": 44, "f_008": 38, "f_015": 47, "f_021": 54}
MANUAL_CROSSINGS = {"walkway:LINE_IN:person": 0, "walkway:LINE_OUT:person": 2}


def main() -> None:
    import cv2

    config = load_config(ROOT / "configs" / "kl_plaza.json")
    detector = OnnxYoloDetector(str(ROOT / "data" / "yolo11n.onnx"),
                                classes=config.classes,
                                confidence=config.confidence_threshold)
    # Per-frame detection count evaluation on sampled frames.
    frame_eval = {}
    for name, manual in MANUAL_FRAME_COUNTS.items():
        frame_path = ROOT / "data" / "frames" / f"{name}.jpg"
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise RuntimeError(f"could not read frame image: {frame_path}")
        dets = detector.detect(frame)
        frame_eval[name] = {"yolo_persons": len(dets), "manual_visual": manual,
                            "missed": manual - len(dets)}
    # Full video run.
    pipeline = Pipeline(config, fps=24.0)
    cap = cv2.VideoCapture(str(ROOT / "data" / "kl_street.mp4"))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {ROOT / 'data' / 'kl_street.mp4'}")
    out_dir = ROOT / "reports" / "kl_plaza"
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    frame_idx = 0
    infer_ms: list[float] = []
    annotated_frames = {}
    from .pipeline import annotate_frame
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        detections = detector.detect(frame)
        infer_ms.append((time.perf_counter() - t0) * 1000.0)
        tracks, _ = pipeline.process_detections(frame_idx, detections)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
            if not writer.isOpened():
                raise RuntimeError(
                    f"could not open video writer for: {out_dir / 'annotated.mp4'}")
        annotated = annotate_frame(frame, tracks, config, pipeline.engine)
        writer.write(annotated)
        if frame_idx in (48, 192, 360, 504):
            annotated_frames[frame_idx] = annotated
        frame_idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    pipeline.engine.finalize(frame_idx)
    for idx, img in annotated_frames.items():
        cv2.imwrite(str(ROOT / "assets" / f"kl_annotated_{idx}.jpg"), img)
    pipeline.export(out_dir)
    system_crossings = {k: v for k, v in pipeline.engine.log.counts().items() if "LINE_" in k}
    for key in MANUAL_CROSSINGS:
        system_crossings.setdefault(key, 0)
    report = {
        "clip": "Pexels 15007806 Kuala Lumpur plaza, 22s, 1280x720, 24fps",
        "clip_url": "https://www.pexels.com/video/people-walking-on-the-street-near-the-buildings-15007806/",
        "model": "YOLO11n ONNX (webnn/yolo11n), imgsz 640, conf 0.30, CPU ONNX Runtime",
        "hardware_note": "Measured on a 1.5 vCPU cloud VM. Expect higher FPS on Vampy's 6GB GPU; re-benchmark there.",
        "frames_processed": frame_idx,
        "inference_timing": fps_report(infer_ms, device="cloud VM CPU (1.5 vCPU)", imgsz=640),
        "frame_count_evaluation": frame_eval,
        "frame_count_note": ("Manual visual counts include distant small figures across the whole plaza. "
                             "YOLO11n at 640px detects mainly near and mid-field people. "
                             "Full-frame crowd counting in dense distant scenes needs a larger model or higher input size."),
        "walkway_crossings_system": system_crossings,
        "walkway_crossings_manual": MANUAL_CROSSINGS,
        "walkway_evaluation": evaluate_counts(system_crossings, MANUAL_CROSSINGS,
                                              duration_s=22.04, clip_name="kl_plaza_walkway"),
        "walkway_manual_note": ("One adult carrying a child walks away through the line: 2 persons. "
                                "A merged adult-child detection counts once. No toward-camera crossings inside the segment."),
        "summary": pipeline.engine.summary(),
        "failure_gallery": [
            "Distant plaza crowd: people under ~20px tall are missed by the nano model at 640px.",
            "Carried child merges with the adult into one detection; crossing count undercounts by one.",
            "Seated pair near the walkway edge: static, correctly produces no crossing.",
            "Camera slow push-in shifts apparent positions; line logic uses ground contact points and hysteresis to resist drift recounts.",
        ],
    }
    (out_dir / "real_clip_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
