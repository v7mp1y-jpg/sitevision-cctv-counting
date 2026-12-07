"""Regression tests for the 2026-12-07 code-review fix round.

Each test reproduces a verified review finding (H1-H3, M1-M8, L1-L8,
nitpicks) and pins the fixed behaviour. Finding IDs match
agensi-runs/2026-12-07/code-reviewer-sitevision.md.
"""
import json
import math
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sitevision import CountingEngine, SiteConfig, Zone, CountingLine, load_config  # noqa: E402
from sitevision.evaluate import fps_report  # noqa: E402
from sitevision.pipeline import Pipeline, sanitize_fps  # noqa: E402
from sitevision.tracker import Detection, IoUTracker, Track  # noqa: E402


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


def run_walk(pipe: Pipeline, bottoms: list[float], cx: float = 0.5, conf: float = 0.9):
    events = []
    for i, bottom in enumerate(bottoms):
        _, ev = pipe.process_detections(i, [person_at(cx, bottom, conf)])
        events.extend(ev)
    return events


# H1: bounded state on long streams -------------------------------------

def test_h1_engine_prunes_dead_track_states():
    engine = CountingEngine(retail_config(), fps=10.0)
    engine.process_frame(0, [Track(tid, "person", (0.4, 0.2, 0.5, 0.5), 0.9,
                                   age_frames=5) for tid in range(1, 61)])
    assert len(engine.states) == 60
    for frame in range(1, 60):
        engine.process_frame(frame, [])
    assert engine.states == {}
    # tracks_seen still reports every track ever created.
    assert engine.summary()["tracks_seen"] == 60


def test_h1_frame_times_ring_buffer_is_bounded():
    pipe = Pipeline(retail_config(), fps=10.0)
    for frame in range(Pipeline.FRAME_TIMES_MAXLEN + 50):
        pipe.process_detections(frame, [])
    assert len(pipe.frame_times_ms) == Pipeline.FRAME_TIMES_MAXLEN


def test_h1_dwell_folds_into_archive_on_prune():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.40, 0.50, 0.60, 0.70, 0.60, 0.50, 0.40, 0.35])
    assert pipe.engine.dwell_seconds  # dwell recorded while track retained
    for frame in range(9, 60):
        pipe.process_detections(frame, [])
    assert pipe.engine.dwell_seconds == {}
    archive = pipe.engine.dwell_archive["floor"]
    assert archive["total_seconds"] > 0
    assert archive["visits"] == 1


# H2: O(1) summary counters ----------------------------------------------

def test_h2_summary_counters_match_event_log():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65, 0.55, 0.46, 0.40, 0.35],
             conf=0.45)
    summary = pipe.engine.summary()
    log = pipe.engine.log
    assert summary["event_counts"] == log.counts()
    assert summary["review_queue_size"] == len(log.review_queue())
    assert summary["totals"] == pipe.engine.totals()
    assert summary["total_events"] == len(log.events)


def test_h2_annotate_frame_uses_totals():
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from sitevision.pipeline import annotate_frame

    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65])
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    out = annotate_frame(frame, [], pipe.config, pipe.engine)
    assert out.shape == frame.shape


# H3: SQLite re-export idempotence ---------------------------------------

def test_h3_sqlite_reexport_does_not_duplicate(tmp_path):
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65])
    n_events = len(pipe.engine.log.events)
    assert n_events > 0
    pipe.export(tmp_path)
    pipe.export(tmp_path)  # re-export into the same directory
    conn = sqlite3.connect(tmp_path / "events.db")
    rows = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    conn.close()
    assert rows == n_events
    assert (tmp_path / "events.csv").read_text().count("LINE_IN") == 1


# M1: endpoint walk-arounds ----------------------------------------------

def test_m1_walk_around_line_endpoint_does_not_count():
    pipe = Pipeline(retail_config(), fps=10.0)
    # Line spans x 0.05..0.95 at y=0.5. Walking down at cx=0.99 passes
    # beyond the segment end: inside the old 5% projection tolerance,
    # but the path never intersects the segment.
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65, 0.75], cx=0.99)
    assert [e for e in events if e.event_type.startswith("LINE")] == []


def test_m1_crossing_at_endpoint_touch_counts():
    pipe = Pipeline(retail_config(), fps=10.0)
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65, 0.75], cx=0.95)
    assert len([e for e in events if e.event_type == "LINE_IN"]) == 1


def test_m1_crossing_inside_span_still_counts_both_directions():
    pipe = Pipeline(retail_config(), fps=10.0)
    events = run_walk(pipe, [0.30, 0.40, 0.46, 0.55, 0.65, 0.55, 0.46, 0.40, 0.30],
                      cx=0.90)
    assert len([e for e in events if e.event_type == "LINE_IN"]) == 1
    assert len([e for e in events if e.event_type == "LINE_OUT"]) == 1


# M2: crossings at the maturity boundary ---------------------------------

def test_m2_crossing_between_frames_2_and_4_counts():
    # Reviewer repro: min_track_frames=3, crossing completes across the
    # maturity boundary. Previously produced no LINE event.
    pipe = Pipeline(retail_config(min_track_frames=3), fps=10.0)
    events = run_walk(pipe, [0.30, 0.40, 0.55, 0.65, 0.75])
    assert len([e for e in events if e.event_type == "LINE_IN"]) == 1


def test_m2_pre_mature_crossing_registers_at_first_mature_frame():
    pipe = Pipeline(retail_config(min_track_frames=5), fps=10.0)
    events = run_walk(pipe, [0.30, 0.40, 0.55, 0.65, 0.75, 0.80])
    ins = [e for e in events if e.event_type == "LINE_IN"]
    assert len(ins) == 1
    assert ins[0].frame == 4  # first frame with age_frames >= 5


def test_m2_track_that_never_matures_still_does_not_count():
    pipe = Pipeline(retail_config(min_track_frames=5), fps=10.0)
    events = run_walk(pipe, [0.30, 0.40, 0.55, 0.65])  # dies at age 4
    assert [e for e in events if e.event_type.startswith("LINE")] == []


# M3: dwell accumulation ---------------------------------------------------

def test_m3_dwell_accumulates_across_reentries():
    pipe = Pipeline(retail_config(), fps=10.0)
    # Visit 1: enter frame 2, exit frame 7 -> 0.5s. Visit 2: enter
    # frame 8, exit frame 14 -> 0.6s. Total must be 1.1s, not 0.6s.
    run_walk(pipe, [0.30, 0.40, 0.50, 0.60, 0.70, 0.60, 0.50, 0.40,
                    0.50, 0.60, 0.70, 0.70, 0.60, 0.50, 0.40])
    dwell = pipe.engine.dwell_seconds
    assert list(dwell.values())[0]["floor"] == pytest.approx(1.1)
    assert list(pipe.engine.dwell_visits.values())[0]["floor"] == 2


# M4: malformed config structures -----------------------------------------

def _write_config(tmp_path, payload) -> Path:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(payload))
    return path


@pytest.mark.parametrize("payload", [
    [],  # root is a list, not an object
    {"zones": [{"name": "z"}]},  # zone without polygon
    {"zones": [{"name": "z", "polygon": [0.5, [0.1, 0.1], [0.2, 0.2]]}]},  # scalar point
    {"zones": [{"name": "z", "polygon": [[True, 0.1], [0.1, 0.1], [0.2, 0.2]]}]},  # bool coord
    {"zones": "not-a-list"},
    {"lines": [{"name": "l", "a": [0.1, 0.1]}]},  # line without b
    {"lines": [{"name": "x" * 65, "a": [0.1, 0.1], "b": [0.2, 0.2]}]},  # line name cap
    {"lines": [{"name": "l", "a": [0.1, 0.1], "b": [0.2, 0.2],
                "in_label": "SAME", "out_label": "SAME"}]},
    {"min_track_frames": "3"},  # string where int required
    {"confidence_threshold": "high"},
    {"classes": [42]},
])
def test_m4_malformed_configs_raise_valueerror(tmp_path, payload):
    with pytest.raises(ValueError):
        load_config(_write_config(tmp_path, payload))


def test_m4_valid_config_still_loads(tmp_path):
    cfg = load_config(_write_config(tmp_path, {
        "zones": [{"name": "z", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]}],
        "lines": [{"name": "l", "a": [0.1, 0.5], "b": [0.9, 0.5]}],
    }))
    assert cfg.zones and cfg.lines


def test_m4_programmatic_scalar_point_raises_valueerror():
    with pytest.raises(ValueError):
        SiteConfig(zones=[Zone("z", [0.5, (0.1, 0.1), (0.2, 0.2)])]).validate()


# M5: benchmark failure budget --------------------------------------------

class _FakeCap:
    def __init__(self, failures_before_frames: int):
        self.failures = failures_before_frames
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.reads <= self.failures:
            return False, None
        return True, object()

    def set(self, *args):
        return True


def test_m5_benchmark_raises_on_empty_video():
    pytest.importorskip("cv2")
    from sitevision.benchmark import collect_frame_times

    with pytest.raises(RuntimeError, match="no readable frames"):
        collect_frame_times(_FakeCap(10_000), lambda f: None, frames=5, warmup=0)


def test_m5_benchmark_recovers_from_transient_failures():
    pytest.importorskip("cv2")
    from sitevision.benchmark import collect_frame_times

    times = collect_frame_times(_FakeCap(2), lambda f: None, frames=3, warmup=1)
    assert len(times) == 3


# M6: ONNX output shape validation -----------------------------------------

@pytest.mark.parametrize("shape", [(1, 300, 6), (1, 85, 8400), (84, 8400), (2, 84, 8400)])
def test_m6_decode_rejects_unexpected_shapes(shape):
    import numpy as np
    from sitevision.detector_onnx import decode_output

    with pytest.raises(ValueError, match="unsupported ONNX output shape"):
        decode_output(np.zeros(shape, dtype=np.float32), 640, 640, 1.0, 0.0, 0.0,
                      ["person"], 0.35)


# M7: containment NMS scope ------------------------------------------------

def _contained_pair_output():
    import numpy as np

    out = np.zeros((1, 84, 8400), dtype=np.float32)
    # Adult: center (320,320), 240x440 -> (200,100)-(440,540).
    out[0, :4, 0] = [320, 320, 240, 440]
    out[0, 4, 0] = 0.90
    # Child fully inside the adult box: (280,300)-(360,520), IoU ~0.17.
    out[0, :4, 1] = [320, 410, 80, 220]
    out[0, 4, 1] = 0.85
    return out


def test_m7_single_pass_decode_keeps_contained_second_person():
    from sitevision.detector_onnx import decode_output

    dets = decode_output(_contained_pair_output(), 640, 640, 1.0, 0.0, 0.0,
                         ["person"], 0.35)
    assert len(dets) == 2


def test_m7_tile_merge_still_suppresses_contained_duplicates():
    from sitevision.detector_onnx import decode_output, merge_tile_results

    dets = decode_output(_contained_pair_output(), 640, 640, 1.0, 0.0, 0.0,
                         ["person"], 0.35)
    merged = merge_tile_results([dets], [(0, 0, 640, 640)], 640, 640)
    assert len(merged) == 1


# M8: writer and fps failures ----------------------------------------------

def test_m8_sanitize_fps():
    assert sanitize_fps(float("nan"), 25.0) == 25.0
    assert sanitize_fps(-3, 25.0) == 25.0
    assert sanitize_fps(0, 25.0) == 25.0
    assert sanitize_fps(None, 25.0) == 25.0
    assert sanitize_fps(30, 25.0) == 30.0


def test_m8_engine_rejects_nan_fps():
    with pytest.raises(ValueError):
        CountingEngine(retail_config(), fps=math.nan)


def test_m8_run_video_raises_when_writer_cannot_open(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    class StubDetector:
        def detect(self, frame):
            return []

    pipe = Pipeline(retail_config(), fps=10.0)
    with pytest.raises(RuntimeError, match="could not open video writer"):
        pipe.run_video(str(video), StubDetector(),
                       out_video=str(tmp_path / "no_such_dir" / "annotated.mp4"))


# Low findings --------------------------------------------------------------

def test_l1_line_labels_appear_in_report_totals():
    cfg = retail_config()
    cfg.lines[0].in_label = "ENTER"
    cfg.lines[0].out_label = "EXIT"
    pipe = Pipeline(cfg, fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.46, 0.55, 0.65])
    assert pipe.engine.summary()["line_totals"]["entrance"] == {"ENTER": 1, "EXIT": 0}


def test_l2_occupancy_alert_inherits_review_flag():
    pipe = Pipeline(retail_config(), fps=10.0)
    for frame, bottom in enumerate([0.30, 0.40, 0.50, 0.60, 0.70, 0.70]):
        dets = [person_at(cx, bottom, conf=0.45) for cx in [0.25, 0.5, 0.75]]
        pipe.process_detections(frame, dets)
    alerts = [e for e in pipe.engine.log.events if e.event_type == "OCCUPANCY_ALERT"]
    assert alerts and all(e.needs_review for e in alerts)


def test_l3_ultralytics_parse_clamps_boxes():
    from sitevision.detector import YoloDetector

    detector = YoloDetector.__new__(YoloDetector)
    detector.id_to_name = {0: "person"}

    class _Val:
        def __init__(self, v):
            self._v = v

        def item(self):
            return self._v

    class _Box:
        def __init__(self, xyxy):
            self._xyxy = xyxy

        def tolist(self):
            return self._xyxy

    class _Boxes:
        id = None
        xyxy = [_Box([-50.0, -20.0, 700.0, 400.0]), _Box([700.0, 10.0, 800.0, 100.0])]
        cls = [_Val(0), _Val(0)]
        conf = [_Val(0.9), _Val(0.9)]

        def __len__(self):
            return 2

    class _Result:
        boxes = _Boxes()

    dets = detector._parse_result(_Result(), 640, 480)
    assert len(dets) == 1  # fully-outside box dropped after clamping
    assert dets[0].bbox[0] == 0.0 and dets[0].bbox[1] == 0.0
    assert dets[0].bbox[2] == 1.0
    assert dets[0].bbox[3] == pytest.approx(400 / 480)


def test_l4_tracker_mixed_external_and_unidentified_detections():
    tracker = IoUTracker()
    first = tracker.update([Detection("person", (0.4, 0.3, 0.5, 0.7), 0.9, track_id=77)])
    assert [t.track_id for t in first] == [77]
    mixed = tracker.update([
        Detection("person", (0.41, 0.3, 0.51, 0.7), 0.9, track_id=77),
        Detection("person", (0.8, 0.3, 0.9, 0.7), 0.9),  # no external ID
    ])
    assert {t.track_id for t in mixed} == {77, 78}
    # Class change on a reused external ID follows the detector.
    changed = tracker.update([Detection("car", (0.41, 0.3, 0.51, 0.7), 0.9, track_id=77)])
    assert changed[0].class_name == "car"


def test_l5_weights_policy(tmp_path):
    from sitevision.cli import check_weights_arg

    assert check_weights_arg("https://example.com/yolo.pt") is not None
    assert check_weights_arg("evil.pt") is not None
    assert check_weights_arg("yolo11n.pt") is None
    local = tmp_path / "custom.pt"
    local.write_bytes(b"weights")
    assert check_weights_arg(str(local)) is None


def test_l5_cli_rejects_unofficial_weights(monkeypatch):
    from sitevision.cli import main

    monkeypatch.setattr(sys, "argv",
                        ["sitevision", "--source", "x.mp4", "--config", "c.json",
                         "--weights", "evil.pt"])
    with pytest.raises(SystemExit):
        main()


def test_l8_device_label_reports_cpu():
    from sitevision.benchmark import device_label_for

    assert device_label_for("cpu") == "CPU (Ultralytics)"
    assert device_label_for("0") == "GPU 0 (Ultralytics)"
    assert device_label_for("cpu", tiled=True) == "CPU (Ultralytics) tiled 2x2 batched"


# Nitpicks and reviewer test gaps -------------------------------------------

def test_nitpick_p50_is_true_median():
    report = fps_report([10.0, 20.0], device="cpu", imgsz=640)
    assert report["p50_ms"] == 15.0


def test_gap_line_out_direction_counts():
    pipe = Pipeline(retail_config(), fps=10.0)
    events = run_walk(pipe, [0.30, 0.40, 0.46, 0.55, 0.65, 0.55, 0.46, 0.40, 0.30])
    assert pipe.engine.summary()["totals"] == {"IN": 1, "OUT": 1}
    assert len([e for e in events if e.event_type == "LINE_OUT"]) == 1


def test_gap_zone_alert_on_entry():
    cfg = retail_config()
    cfg.zones[0].alert_on_entry = True
    pipe = Pipeline(cfg, fps=10.0)
    events = run_walk(pipe, [0.30, 0.35, 0.40, 0.50, 0.60, 0.70])
    assert [e for e in events if e.event_type == "ZONE_ALERT"]


def test_gap_finalize_is_idempotent():
    pipe = Pipeline(retail_config(), fps=10.0)
    run_walk(pipe, [0.30, 0.35, 0.40, 0.50, 0.60, 0.70])
    first = pipe.engine.finalize(6)
    total = len(pipe.engine.log.events)
    second = pipe.engine.finalize(6)
    assert first and second == []
    assert len(pipe.engine.log.events) == total
