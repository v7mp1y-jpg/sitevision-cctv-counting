# Model Card: SiteVision v0.1

## System
YOLO11 (Ultralytics, COCO pretrained) detection with ByteTrack persistent IDs, a NumPy counting engine (line hysteresis, zone occupancy, dwell), and a CSV/SQLite event log with a low-confidence review queue. IoU tracker fallback for weight-free testing.

## Intended use
Footfall counting for retail entries, vehicle counting for parking and gates, restricted-zone and overcrowding alerts for warehouses and sites. Aggregate counts and operational alerts.

## Out of scope
- Face identification or biometric recognition. SiteVision counts classes, not identities.
- Safety-critical decisions without human review. Low-confidence and inferred events are flagged for review.
- Covert surveillance. Deploy with notice and consent per local law.

## Evaluation
1. Counting logic: scripted scene, ground truth by construction (4 IN, 1 OUT, loiterer excluded, low-confidence flagged). Exact result.
2. Detector on real video: per-clip manual counts vs system counts, absolute and percentage error, error per hour, FPS p50/p95 on stated hardware. Every number ships with clip conditions.
3. Failure gallery: occlusion in crowds, night and low light, small distant people, ID switches at crossings, held objects mistaken for classes.

## Limitations
COCO classes only. Accuracy degrades with occlusion, steep angles away from the entry axis, and dense crowds. Track loss inside a zone produces an inferred exit, flagged for review. RTSP reliability depends on network and camera encoder settings.

## Ethics and privacy
No face recognition, no identity storage. Events store class, track number, zone, and confidence. Video retention is the deployer's policy choice, documented at handover.
