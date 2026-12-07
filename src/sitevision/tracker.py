"""Lightweight IoU tracker with persistent IDs.

When Ultralytics tracking (ByteTrack) is available, the detector layer
supplies track IDs directly and this tracker is bypassed. This fallback
keeps the counting pipeline testable and runnable on any machine:
greedy IoU matching, track birth/death with a missed-frame budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import iou

BBox = tuple[float, float, float, float]


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: BBox
    confidence: float
    age_frames: int = 1
    missed_frames: int = 0


@dataclass
class Detection:
    class_name: str
    bbox: BBox
    confidence: float
    track_id: int | None = None  # set when an external tracker provides it


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Track]:
        # Detections with external IDs (ByteTrack) are trusted and refresh
        # state directly. Detections without IDs in the same frame still
        # go through IoU matching: a mixed frame must not drop the
        # external IDs or split their tracks.
        active: list[Track] = []
        external_ids: set[int] = set()
        unidentified: list[Detection] = []
        for d in detections:
            if d.track_id is None:
                unidentified.append(d)
                continue
            tid = int(d.track_id)
            external_ids.add(tid)
            if tid in self.tracks:
                t = self.tracks[tid]
                t.bbox, t.confidence = d.bbox, d.confidence
                # A reused ID whose class changed follows the detector's
                # current classification instead of the stale original.
                t.class_name = d.class_name
                t.age_frames += 1
                t.missed_frames = 0
            else:
                t = Track(tid, d.class_name, d.bbox, d.confidence)
                self.tracks[tid] = t
                self._next_id = max(self._next_id, tid + 1)
            active.append(t)

        # Greedy IoU matching, same class only, against tracks not already
        # refreshed by an external ID this frame.
        pairs: list[tuple[float, int, int]] = []
        for tid, track in self.tracks.items():
            if tid in external_ids:
                continue
            for di, det in enumerate(unidentified):
                if det.class_name != track.class_name:
                    continue
                score = iou(track.bbox, det.bbox)
                if score >= self.iou_threshold:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for score, tid, di in pairs:
            if tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            track = self.tracks[tid]
            track.bbox = unidentified[di].bbox
            track.confidence = unidentified[di].confidence
            track.age_frames += 1
            track.missed_frames = 0
            active.append(track)
        for di, det in enumerate(unidentified):
            if di not in used_dets:
                track = Track(self._next_id, det.class_name, det.bbox, det.confidence)
                self._next_id += 1
                self.tracks[track.track_id] = track
                active.append(track)
        self._age_missing({t.track_id for t in active})
        return active

    def _age_missing(self, active_ids: set[int]) -> None:
        dead = []
        for tid, track in self.tracks.items():
            if tid not in active_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
