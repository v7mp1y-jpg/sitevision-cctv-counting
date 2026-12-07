# SiteVision

CCTV people and vehicle counting with zone alerts. Point it at a video file, a webcam, or an RTSP stream. It tracks every person and vehicle, counts line crossings in both directions, watches zones for entries and overcrowding, and writes an event log you can audit.

Built by Farhan Ali Baloch (SZABIST Hyderabad, BSAI 2027) as an evaluated computer vision system: measured counts against manual ground truth, a failure gallery, and a human review queue for low-confidence events.

![SiteVision on a real plaza clip](assets/kl_annotated_192.jpg)

Annotated demo video: `assets/kl_demo_annotated.mp4`. Scripted counting-logic demo: `assets/demo_frame_40.png`.

## What it does

- **Counting lines** with hysteresis and confirmation frames. A person loitering on the line does not inflate the count. Each track counts once per direction change.
- **Zones** as polygons in a JSON config. Entry, exit, dwell time, occupancy, restricted-zone alerts, and overcrowding alerts.
- **Tracking** with ByteTrack through Ultralytics YOLO11, plus a built-in IoU tracker fallback so the pipeline runs and tests without model weights.
- **Event log** in CSV and SQLite with one schema. Low-confidence events are flagged for human review instead of being silently trusted.
- **Evaluation harness** that compares system counts to manual counts per clip: absolute error, percentage error, error per hour, FPS percentiles.

## Quick start

```bash
pip install -r requirements.txt
python -m sitevision.cli --source clip.mp4 --config configs/retail_entry.json --out outputs/run1
python -m sitevision.cli --source 0 --config configs/retail_entry.json --out outputs/live
python -m sitevision.cli --source rtsp://user:pass@camera/stream --config configs/parking_zone.json --out outputs/rtsp
```

No GPU stack? The ONNX detector runs YOLO11n on CPU with ONNX Runtime alone:

```bash
pip install onnxruntime opencv-python-headless
PYTHONPATH=src python -m sitevision.run_real_clip
```

Outputs: `annotated.mp4`, `events.csv`, `events.db`, `report.json` with totals, occupancy, dwell times, and timing.

## Evaluation

Counting logic is verified by a scripted scene with known ground truth: 4 entries, 1 exit, one on-line loiterer who must not count, one low-confidence entrant who must land in the review queue. Result: exact counts, 0 error, review queue populated. That verifies the counting engine.

Real-clip test, Kuala Lumpur plaza (Pexels 15007806, 22s, 1280x720): YOLO11n ONNX at 640px on CPU.

- Walkway line crossings: system 1 OUT vs manual 2 (one adult carrying a child, merged into one detection), 0 IN vs manual 0. The miss is documented, not hidden.
- Full-frame person counts: system 12-14 per sampled frame vs manual visual counts of 38-54. The nano model at 640px misses distant small figures in a dense plaza. Entry counting with near-field cameras is the v1 envelope; dense distant crowds need a larger model or higher input size.
- Tiled inference upgrade (2x2 overlapping tiles plus full frame, containment-aware NMS): 22-27 people per frame, 0.41-0.71 of the manual visual count, roughly double the single-pass detection of distant people. Cost is about 700ms per frame on a small cloud CPU, so tiled mode targets GPU deployment, where all crops run as one batched forward pass. On Pascal GPUs (GTX 10xx) FP32 beats FP16, whose rate is 1:64 of FP32 on cc 6.1, so half precision stays off there.
- Speed: measured on target hardware below. Cloud CPU baseline: 6.4 FPS mean on a 1.5 vCPU VM (p50 150ms, p95 232ms).

Full report: `reports/kl_plaza/real_clip_report.json`. Failure gallery in the model card.

81 unit tests cover geometry, config validation, tracking identity, line hysteresis, zone occupancy, lost-track closure, review flagging, ONNX decoding, tiled merging, exports, evaluation math, bounded long-stream state, idempotent export, true segment crossings, config error paths, and the security controls below. CI runs the suite plus a bandit security lint on every push.

## Security

SiteVision is a local CLI: no server, no open ports, no telemetry, no outbound requests of its own. SQL writes are parameterized, CSV exports are neutralized against spreadsheet formula injection, RTSP credentials are redacted from errors and logs, configs are strictly validated with resource caps, model weights load from local files or official names only (remote URLs are rejected), and the Docker image runs as a non-root user. See [SECURITY.md](SECURITY.md) for the full model, operator guidance, and how to report a vulnerability.

## Speed on target hardware

Benchmarked 2026-12-07 on a GTX 1060 6GB laptop GPU, KL plaza clip, FP32 (Pascal FP16 is 1:64 rate, so half precision stays off). Reproduce with `python -m sitevision.benchmark` (see `RUN_BENCHMARK.md`).

| Mode | Mean ms/frame | p95 ms | FPS | Real-time at 24fps |
| --- | ---: | ---: | ---: | --- |
| Single-pass 640 | 24.9 | 36.0 | **40.2** | Yes |
| Tiled 2x2 batched, 512 | 45.4 | 65.7 | **22.0** | Near (frame-skip ~1 in 12) |
| Tiled 2x2 batched, 640 | 55.5 | 65.2 | **18.0** | No, recorded video |
| Cloud CPU 1.5 vCPU, single | 157 | 232 | 6.4 | No |
| Cloud CPU 1.5 vCPU, tiled | 726 | 890 | 1.4 | No |

Mode guidance from these numbers: single-pass is the live default (40 FPS keeps up with a 24-30fps camera on a 2016 laptop GPU, with headroom for a second sampled stream). Tiled-512 is the live high-accuracy option when distant people matter, at a small frame-skip cost. Tiled-640 is for recorded footage and audits. Raw outputs in `reports/fps_gpu_*.json` and `reports/fps_benchmark_cloud*.json`.

![Occupancy chart](assets/occupancy_chart.png)

## Architecture

```
Video / webcam / RTSP
  -> YOLO11 detector (Ultralytics, ByteTrack IDs)
  -> tracker (persistent IDs, missed-frame budget)
  -> counting engine (lines, zones, dwell, alerts)
  -> event log (CSV + SQLite, review queue)
  -> report (totals, occupancy, FPS, evaluation)
```

The core library depends only on NumPy. Ultralytics and OpenCV live in the detector and capture layer. Coordinates are normalized, so one config survives resolution changes.

## Configuration

Zones and lines live in JSON, validated strictly at startup. A malformed polygon fails loudly instead of miscounting quietly. See `configs/retail_entry.json` and `configs/parking_zone.json`.

## Limitations

- Pretrained COCO classes only in v1: person, car, motorcycle, bus, truck. PPE and license plates need fine-tuned weights, scoped as add-ons.
- Counting accuracy depends on camera angle, occlusion, and crowd density. Steep top-down or entry-facing angles count best. The evaluation harness exists to measure this per site, not to hide it.
- Tracks lost inside a zone close with an inferred, review-flagged exit. Inferred exits are never presented as observed.

## License

MIT. YOLO weights are subject to the Ultralytics license for commercial deployment. Review it before selling deployments.
