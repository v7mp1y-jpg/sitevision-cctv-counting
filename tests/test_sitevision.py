"""SiteVision pipeline tests on scripted detections.

These verify counting logic, geometry, tracking, config validation, and
evaluation math. They are engineering verification, not detector accuracy
claims. Detector accuracy is measured separately against manual counts
on real clips.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sitevision import CountingEngine, SiteConfig, Zone, CountingLine, load_config  # noqa: E402
from sitevision.evaluate import evaluate_counts, fps_report  # noqa: E402
from sitevision.geometry import iou, point_in_polygon, segments_cross, side_of_line  # noqa: E402
from sitevision.pipeline import Pipeline  # noqa: E402
from sitevision.tracker import Detection, IoUTracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def person_at(cx: float, bottom: float, conf: float = 0.9, w: float = 0.08, h: float = 0.3):
    return Detection("person", (cx - w / 2, bottom - h, cx + w / 2, bottom), conf)


def retail_config(**overrides):
    cfg = SiteConfig(
        site_name="test_shop", classes=["person"],
        zones=[Zone("floor", [(0.05, 0.45), (0.95, 0.45), (0.95, 0.98), (0.05, 0.98)],
                    max_occupancy=2)],
        lines=[CountingLine("entrance", (0.05, 0.5), (0.95, 0.5))],
        min_track_frames=2)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg.validate()


# Geometry
def test_point_in_polygon_inside_outside_boundary():
    square = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    assert point_in_polygon((0.5, 0.5), square)
    assert not point_in_polygon((0.05, 0.5), square)
    assert point_in_polygon((0.1, 0.5), square)  # boundary counts


def test_point_in_polygon_rejects_small_polygon():
    with pytest.raises(ValueError):
        point_in_polygon((0.5, 0.5), [(0.0, 0.0), (1.0, 1.0)])


def test_side_of_line_signs():
    a, b = (0.0, 0.5), (1.0, 0.5)
    assert side_of_line((0.5, 0.8), a, b) == 1
    assert side_of_line((0.5, 0.2), a, b) == -1
    assert side_of_line((0.5, 0.5), a, b) == 0


def test_segments_cross_true_and_false():
    assert segments_cross((0.5, 0.2), (0.5, 0.8), (0.1, 0.5), (0.9, 0.5))
    assert not segments_cross((0.5, 0.2), (0.5, 0.4), (0.1, 0.5), (0.9, 0.5))


def test_iou_identical_and_disjoint():
    box = (0.1, 0.1, 0.5, 0.5)
    assert iou(box, box) == pytest.approx(1.0)
    assert iou(box, (0.6, 0.6, 0.9, 0.9)) == 0.0


# Config
def test_config_rejects_unknown_class():
    with pytest.raises(ValueError):
        SiteConfig(classes=["hovercraft"]).validate()


def test_config_rejects_out_of_range_polygon():
    with pytest.raises(ValueError):
        SiteConfig(zones=[Zone("z", [(0.0, 0.0), (1.2, 0.0), (0.5, 0.5)])]).validate()


def test_config_rejects_degenerate_line():
    with pytest.raises(ValueError):
        SiteConfig(lines=[CountingLine("l", (0.5, 0.5), (0.5, 0.5))]).validate()


def test_load_sample_configs():
    for name in ["retail_entry.json", "parking_zone.json"]:
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.zones and cfg.lines


# Tracker
def test_tracker_keeps_id_for_moving_object():
    tracker = IoUTracker()
    first = tracker.update([person_at(0.30, 0.60)])
    second = tracker.update([person_at(0.32, 0.62)])
    assert first[0].track_id == second[0].track_id
    assert second[0].age_frames == 2


def test_tracker_new_id_for_distant_object():
    tracker = IoUTracker()
    a = tracker.update([person_at(0.15, 0.60)])
    b = tracker.update([person_at(0.85, 0.60)])
    assert a[0].track_id != b[0].track_id


def test_tracker_trusts_external_ids():
    tracker = IoUTracker()
    det = Detection("person", (0.4, 0.3, 0.5, 0.7), 0.9, track_id=77)
    tracks = tracker.update([det])
    assert tracks[0].track_id == 77


# Counting
def run_walk(pipe: Pipeline, bottoms: list[float], cx: float = 0.5, conf: float = 0.9):
    events = []
    for i, bottom in enumerate(bottoms):
        _, ev = pipe.process_detections(i, [person_at(cx, bottom, conf)])
        events.extend(ev)
    return events


def test_line_crossing_counts_in_once():
    pipe = Pipeline(retail_config(), fps=10.0)
    # Person walks downward across the y=0.5 entrance line into the shop.
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65, 0.75])
    ins = [e for e in events if e.event_type == "LINE_IN"]
    assert len(ins) == 1
    assert pipe.engine.summary()["totals"] == {"IN": 1, "OUT": 0}


def test_on_line_loiter_jitter_never_counts():
    pipe = Pipeline(retail_config(), fps=10.0)
    # Approaches the line, jitters +-0.02 around it, retreats. Zero counts.
    bottoms = [0.30, 0.35, 0.40, 0.45, 0.48, 0.52, 0.48, 0.52, 0.48, 0.52, 0.45, 0.40, 0.35]
    events = run_walk(pipe, bottoms)
    assert [e for e in events if e.event_type.startswith("LINE")] == []


def test_line_jitter_does_not_recount():
    pipe = Pipeline(retail_config(), fps=10.0)
    bottoms = [0.30, 0.35, 0.40, 0.55, 0.65, 0.55, 0.65, 0.55, 0.65]
    events = run_walk(pipe, bottoms)
    ins = [e for e in events if e.event_type == "LINE_IN"]
    assert len(ins) == 1


def test_zone_enter_exit_and_occupancy():
    pipe = Pipeline(retail_config(), fps=10.0)
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.60, 0.50, 0.40, 0.35])
    types = [e.event_type for e in events]
    assert "ZONE_ENTER" in types
    assert "ZONE_EXIT" in types
    assert pipe.engine.occupancy["floor"] == 0


def test_lost_track_closes_zone_with_review_exit():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.50, 0.60, 0.70])
    assert pipe.engine.occupancy["floor"] == 1
    # Person vanishes (occlusion). After the grace budget the zone closes
    # with an inferred, review-flagged exit.
    for frame in range(6, 30):
        pipe.process_detections(frame, [])
    exits = [e for e in pipe.engine.log.events if e.event_type == "ZONE_EXIT"]
    assert exits and exits[0].needs_review is True
    assert pipe.engine.occupancy["floor"] == 0


def test_immature_track_does_not_count():
    pipe = Pipeline(retail_config(min_track_frames=5), fps=10.0)
    events = run_walk(pipe, [0.30, 0.60])  # only 2 frames of life
    assert [e for e in events if e.event_type.startswith("LINE")] == []


def test_low_confidence_event_flagged_for_review():
    pipe = Pipeline(retail_config(), fps=10.0)
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65], conf=0.45)
    ins = [e for e in events if e.event_type == "LINE_IN"]
    assert ins and ins[0].needs_review is True
    assert pipe.engine.log.review_queue()


def test_occupancy_alert_fires_over_limit():
    pipe = Pipeline(retail_config(), fps=10.0)
    # Three people walk into the zone together and stay. Cap is 2.
    for frame, bottom in enumerate([0.30, 0.40, 0.50, 0.60, 0.70, 0.70]):
        dets = [person_at(cx, bottom) for cx in [0.25, 0.5, 0.75]]
        pipe.process_detections(frame, dets)
    assert pipe.engine.occupancy["floor"] == 3
    alerts = [e for e in pipe.engine.log.events if e.event_type == "OCCUPANCY_ALERT"]
    assert len(alerts) >= 1


def test_dwell_time_recorded_on_exit():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.70, 0.70, 0.60, 0.50, 0.40, 0.35])
    dwell = pipe.engine.dwell_seconds
    assert dwell
    assert list(dwell.values())[0]["floor"] > 0


def test_pipeline_filters_classes_and_confidence():
    pipe = Pipeline(retail_config(), fps=10.0)
    car = Detection("car", (0.4, 0.4, 0.6, 0.7), 0.95)
    faint = person_at(0.5, 0.6, conf=0.20)
    tracks, _ = pipe.process_detections(0, [car, faint])
    assert tracks == []


# Events and evaluation
def test_event_log_exports(tmp_path):
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65])
    out = pipe.export(tmp_path)
    assert Path(out["events_csv"]).read_text().count("LINE_IN") == 1
    assert Path(out["events_db"]).exists()


def test_evaluate_counts_error_math():
    report = evaluate_counts({"entrance:LINE_IN:person": 9, "entrance:LINE_OUT:person": 4},
                             {"entrance:LINE_IN:person": 10, "entrance:LINE_OUT:person": 4},
                             duration_s=600, clip_name="demo")
    assert report["total_abs_error"] == 1
    assert report["overall_pct_error"] == pytest.approx(7.14)
    assert report["per_key"]["entrance:LINE_IN:person"]["error"] == -1


def test_fps_report_percentiles():
    report = fps_report([10.0] * 90 + [50.0] * 10, device="cpu", imgsz=640)
    assert report["p50_ms"] == 10.0
    assert report["p95_ms"] == 50.0
    assert report["fps_mean"] > 0


# ONNX detector decoding (no model file needed)
def test_onnx_decode_and_nms():
    import numpy as np
    from sitevision.detector_onnx import decode_output

    out = np.zeros((1, 84, 8400), dtype=np.float32)
    # Two overlapping person boxes at 640px letterbox coords, one car.
    out[0, :4, 0] = [320, 320, 80, 200]
    out[0, 4, 0] = 0.9
    out[0, :4, 1] = [324, 322, 80, 200]
    out[0, 4, 1] = 0.8
    out[0, :4, 2] = [120, 400, 160, 90]
    out[0, 6, 2] = 0.85  # car = class 2 -> row 4+2
    dets = decode_output(out, 1280, 720, scale=0.5, pad_x=0.0, pad_y=140.0,
                         classes=["person", "car"], confidence=0.35)
    names = sorted(d.class_name for d in dets)
    assert names == ["car", "person"]  # duplicate person suppressed by NMS
    person = [d for d in dets if d.class_name == "person"][0]
    assert person.confidence == pytest.approx(0.9)
    assert 0.0 <= person.bbox[0] < person.bbox[2] <= 1.0


def test_onnx_decode_filters_unwanted_classes():
    import numpy as np
    from sitevision.detector_onnx import decode_output

    out = np.zeros((1, 84, 8400), dtype=np.float32)
    out[0, :4, 0] = [320, 320, 80, 200]
    out[0, 4 + 15, 0] = 0.95  # cat, not wanted
    dets = decode_output(out, 1280, 720, 0.5, 0.0, 140.0, ["person"], 0.35)
    assert dets == []


def test_run_tiled_maps_boxes_and_merges():
    import numpy as np
    from sitevision.detector_onnx import run_tiled

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    calls = []

    def fake_detect(img):
        calls.append(img.shape)
        # One person centered in whatever crop it receives.
        return [Detection("person", (0.4, 0.4, 0.6, 0.6), 0.9)]

    dets = run_tiled(fake_detect, frame, tiles=2)
    assert len(calls) == 5  # full frame + 4 tiles
    assert dets  # merged detections survive NMS
    for d in dets:
        assert 0.0 <= d.bbox[0] < d.bbox[2] <= 1.0


def test_tile_crops_and_batched_merge_match_sequential():
    import numpy as np
    from sitevision.detector_onnx import run_tiled, run_tiled_batched, tile_crops

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crops = tile_crops(frame, tiles=2)
    assert len(crops) == 5
    assert crops[0][1] == (0, 0, 100, 100)

    def fake_detect(img):
        return [Detection("person", (0.4, 0.4, 0.6, 0.6), 0.9)]

    def fake_batch(imgs):
        return [fake_detect(img) for img in imgs]

    seq = run_tiled(fake_detect, frame, tiles=2)
    bat = run_tiled_batched(fake_batch, frame, tiles=2)
    assert [d.bbox for d in seq] == [d.bbox for d in bat]
    assert bat


def test_redact_source_masks_rtsp_credentials():
    from sitevision.pipeline import redact_source

    assert redact_source("rtsp://admin:secret@192.168.1.10:554/stream") == \
        "rtsp://***@192.168.1.10:554/stream"
    assert redact_source("clip.mp4") == "clip.mp4"
    assert redact_source(0) == "0"


def test_csv_export_neutralizes_formula_injection(tmp_path):
    from sitevision.events import Event, EventLog

    log = EventLog()
    log.add(Event(frame=1, timestamp_s=0.04, event_type="ZONE_ENTER",
                  track_id=1, class_name="person", zone="=cmd|' /C calc'!A0"))
    out = tmp_path / "events.csv"
    log.to_csv(out)
    text = out.read_text()
    assert "'=cmd" in text


def test_config_resource_caps():
    from sitevision.config import SiteConfig, Zone

    cfg = SiteConfig(zones=[Zone(name=f"z{i}", polygon=[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)])
                            for i in range(65)])
    with pytest.raises(ValueError):
        cfg.validate()
    big = SiteConfig(zones=[Zone(name="z", polygon=[(0.0, 0.0)] * 257)])
    with pytest.raises(ValueError):
        big.validate()


def test_summary_shape():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65])
    summary = pipe.engine.summary()
    assert summary["totals"]["IN"] == 1
    assert summary["tracks_seen"] == 1
    assert summary["total_events"] >= 2
