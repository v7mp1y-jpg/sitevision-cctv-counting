"""Scripted demo scene with known ground truth.

Six shoppers walk through a retail entrance: four enter, two of those
leave, one loiters near the line (jitter case), one low-confidence
detection tests the review queue. Ground truth is known by construction,
so the evaluation report measures the counting logic exactly.

This demo verifies counting logic. It is not detector accuracy evidence.
Detector accuracy comes from evaluate_counts on real clips with manual
counts.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import CountingLine, SiteConfig, Zone
from .evaluate import evaluate_counts
from .pipeline import Pipeline
from .tracker import Detection

FPS = 10.0
FRAMES = 60


def _person(cx: float, bottom: float, conf: float = 0.92) -> Detection:
    return Detection("person", (cx - 0.04, bottom - 0.30, cx + 0.04, bottom), conf)


def _path(start: float, end: float, f0: int, f1: int, frame: int) -> float | None:
    if frame < f0 or frame > f1:
        return None
    t = (frame - f0) / max(1, f1 - f0)
    return start + (end - start) * t


def scene_detections(frame: int) -> list[Detection]:
    dets: list[Detection] = []
    # Shopper A: enters, stays.
    b = _path(0.25, 0.80, 0, 25, frame)
    if b is not None:
        dets.append(_person(0.30, b))
    elif frame > 25:
        dets.append(_person(0.30, 0.80))
    # Shopper B: enters, stays.
    b = _path(0.25, 0.75, 8, 32, frame)
    if b is not None:
        dets.append(_person(0.48, b))
    elif frame > 32:
        dets.append(_person(0.48, 0.75))
    # Shopper C: enters, then leaves.
    if frame <= 30:
        b = _path(0.25, 0.78, 15, 30, frame)
        if b is not None:
            dets.append(_person(0.62, b))
    else:
        b = _path(0.78, 0.28, 35, 55, frame)
        if b is not None:
            dets.append(_person(0.62, b))
    # Shopper D: enters with low confidence (review queue case), stays.
    b = _path(0.25, 0.72, 20, 42, frame)
    if b is not None:
        dets.append(_person(0.78, b, conf=0.45))
    elif frame > 42:
        dets.append(_person(0.78, 0.72, conf=0.45))
    # Shopper E: approaches the line, jitters on it, retreats. Must not count.
    if 5 <= frame <= 45:
        if frame < 20:
            b = _path(0.25, 0.48, 5, 20, frame)
        elif frame <= 32:
            b = 0.50 + (0.02 if frame % 2 else -0.02)
        else:
            b = _path(0.48, 0.25, 33, 45, frame)
        if b is not None:
            dets.append(_person(0.15, b))
    return dets


GROUND_TRUTH = {
    "entrance:LINE_IN:person": 4,   # A, B, C, D enter. E never commits.
    "entrance:LINE_OUT:person": 1,  # C leaves.
}


def run_demo(out_dir: str | Path) -> dict:
    config = SiteConfig(
        site_name="retail_entry_demo", classes=["person"],
        zones=[Zone("shop_floor", [(0.05, 0.45), (0.95, 0.45), (0.95, 0.98), (0.05, 0.98)],
                    max_occupancy=25)],
        lines=[CountingLine("entrance", (0.05, 0.5), (0.95, 0.5))],
        min_track_frames=3)
    pipeline = Pipeline(config, fps=FPS)
    occupancy_series = []
    for frame in range(FRAMES):
        pipeline.process_detections(frame, scene_detections(frame))
        occupancy_series.append(pipeline.engine.occupancy["shop_floor"])
    pipeline.engine.finalize(FRAMES)
    report = pipeline.report(device="scripted-demo (counting logic only)")
    system_counts = {k: v for k, v in pipeline.engine.log.counts().items()
                     if "LINE_" in k}
    evaluation = evaluate_counts(system_counts, GROUND_TRUTH,
                                 duration_s=FRAMES / FPS, clip_name="scripted_retail_demo")
    report["evaluation_vs_ground_truth"] = evaluation
    report["occupancy_series"] = occupancy_series
    report["scope"] = ("Scripted scene: verifies counting, dedup, jitter handling, "
                       "and review flagging against known ground truth. "
                       "Not detector accuracy on real video.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipeline.export(out)
    (out / "demo_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    result = run_demo(Path(__file__).resolve().parents[2] / "reports" / "demo")
    print(json.dumps({"totals": result["totals"],
                      "evaluation": result["evaluation_vs_ground_truth"],
                      "review_queue": result["review_queue_size"]}, indent=2))
