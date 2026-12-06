"""Counting engine: line crossings, zone occupancy, dwell, alerts.

Rules that separate a counter from a demo:
- A track must live at least min_track_frames before it can count.
- Each track crosses a line once per direction change, deduplicated by
  remembering the last confirmed side. Jitter on the line cannot recount.
- Zone entry/exit uses the ground contact point (bbox bottom center).
- Low-confidence crossings are flagged needs_review, not hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import SiteConfig
from .events import Event, EventLog
from .geometry import bbox_bottom_center, point_in_polygon, segments_cross, side_of_line
from .tracker import Track


@dataclass
class TrackState:
    track_id: int
    class_name: str
    first_frame: int
    last_point: tuple[float, float] | None = None
    line_sides: dict[str, int] = field(default_factory=dict)
    line_pending: dict[str, tuple[int, int]] = field(default_factory=dict)  # line -> (side, frames)
    zones_inside: set[str] = field(default_factory=set)
    zone_entry_frame: dict[str, int] = field(default_factory=dict)
    counted_lines: dict[str, str] = field(default_factory=dict)  # line -> last direction
    absent_frames: int = 0
    last_confidence: float = 1.0


class CountingEngine:
    def __init__(self, config: SiteConfig, fps: float = 25.0, grace_frames: int = 15):
        self.config = config.validate()
        self.fps = fps
        # A track missing for a few frames (occlusion, detector flicker) is
        # not gone. Zone occupancy closes only after grace_frames absent,
        # matching the tracker budget, or at finalize().
        self.grace_frames = grace_frames
        self.log = EventLog()
        self.states: dict[int, TrackState] = {}
        self.occupancy: dict[str, int] = {z.name: 0 for z in config.zones}
        self.dwell_seconds: dict[int, dict[str, float]] = {}

    def process_frame(self, frame_idx: int, tracks: list[Track]) -> list[Event]:
        ts = frame_idx / self.fps if self.fps > 0 else 0.0
        new_events: list[Event] = []
        seen_ids = set()
        for track in tracks:
            seen_ids.add(track.track_id)
            state = self.states.get(track.track_id)
            if state is None:
                state = TrackState(track.track_id, track.class_name, frame_idx)
                self.states[track.track_id] = state
            point = bbox_bottom_center(track.bbox)
            state.absent_frames = 0
            state.last_confidence = track.confidence
            mature = track.age_frames >= self.config.min_track_frames
            if mature:
                new_events.extend(self._check_lines(frame_idx, ts, track, state, point))
                new_events.extend(self._check_zones(frame_idx, ts, track, state, point))
            state.last_point = point
        # Tracks absent beyond the grace budget while inside a zone: close
        # occupancy with a review-flagged exit. The track was lost, so the
        # exit is inferred, never presented as observed.
        for tid, state in list(self.states.items()):
            if tid not in seen_ids:
                state.absent_frames += 1
                if state.absent_frames > self.grace_frames and state.zones_inside:
                    new_events.extend(self._close_zones(frame_idx, ts, state, inferred=True))
        for e in new_events:
            self.log.add(e)
        return new_events

    def _close_zones(self, frame_idx, ts, state, inferred: bool) -> list[Event]:
        events = []
        for zone_name in list(state.zones_inside):
            self.occupancy[zone_name] = max(0, self.occupancy[zone_name] - 1)
            self._record_dwell(state, zone_name, frame_idx)
            events.append(Event(
                frame=frame_idx, timestamp_s=round(ts, 3),
                event_type="ZONE_EXIT", track_id=state.track_id,
                class_name=state.class_name, zone=zone_name,
                confidence=round(state.last_confidence, 4),
                needs_review=inferred))
        state.zones_inside.clear()
        return events

    def finalize(self, frame_idx: int) -> list[Event]:
        """Close all open zone occupancy at end of video."""
        ts = frame_idx / self.fps if self.fps > 0 else 0.0
        events: list[Event] = []
        for state in self.states.values():
            if state.zones_inside:
                events.extend(self._close_zones(frame_idx, ts, state, inferred=True))
        for e in events:
            self.log.add(e)
        return events

    # Hysteresis: a crossing counts only when the track is clearly beyond
    # the line (signed distance past the band) for CONFIRM_FRAMES in a row.
    # A person loitering on the line jitters inside the band and never counts.
    LINE_BAND = 0.02
    CONFIRM_FRAMES = 2

    def _check_lines(self, frame_idx, ts, track, state, point) -> list[Event]:
        events = []
        if state.last_point is None:
            return events
        for line in self.config.lines:
            length = ((line.b[0] - line.a[0]) ** 2 + (line.b[1] - line.a[1]) ** 2) ** 0.5
            cross = ((line.b[0] - line.a[0]) * (point[1] - line.a[1])
                     - (line.b[1] - line.a[1]) * (point[0] - line.a[0]))
            dist = cross / length if length else 0.0
            raw_side = 1 if dist > self.LINE_BAND else (-1 if dist < -self.LINE_BAND else 0)
            confirmed = state.line_sides.get(line.name, 0)
            if raw_side == 0:
                state.line_pending[line.name] = (0, 0)
                continue
            pending_side, pending_frames = state.line_pending.get(line.name, (0, 0))
            pending_frames = pending_frames + 1 if pending_side == raw_side else 1
            state.line_pending[line.name] = (raw_side, pending_frames)
            if pending_frames < self.CONFIRM_FRAMES:
                continue
            if confirmed == 0:
                state.line_sides[line.name] = raw_side  # first stable side: no count
                continue
            if raw_side != confirmed:
                # Guard endpoint flips: the point must project onto the
                # segment span, not swing around a line endpoint.
                vx, vy = line.b[0] - line.a[0], line.b[1] - line.a[1]
                t = ((point[0] - line.a[0]) * vx + (point[1] - line.a[1]) * vy) / (length * length)
                if -0.05 <= t <= 1.05:
                    direction = "LINE_IN" if raw_side > 0 else "LINE_OUT"
                    state.line_sides[line.name] = raw_side
                    state.counted_lines[line.name] = direction
                    events.append(Event(
                        frame=frame_idx, timestamp_s=round(ts, 3),
                        event_type=direction, track_id=track.track_id,
                        class_name=track.class_name, line=line.name,
                        confidence=round(track.confidence, 4),
                        needs_review=track.confidence < self.config.review_threshold))
        return events

    def _check_zones(self, frame_idx, ts, track, state, point) -> list[Event]:
        events = []
        for zone in self.config.zones:
            inside = point_in_polygon(point, zone.polygon)
            was_inside = zone.name in state.zones_inside
            if inside and not was_inside:
                state.zones_inside.add(zone.name)
                state.zone_entry_frame[zone.name] = frame_idx
                self.occupancy[zone.name] += 1
                events.append(Event(
                    frame=frame_idx, timestamp_s=round(ts, 3),
                    event_type="ZONE_ENTER", track_id=track.track_id,
                    class_name=track.class_name, zone=zone.name,
                    confidence=round(track.confidence, 4),
                    needs_review=track.confidence < self.config.review_threshold))
                if zone.alert_on_entry:
                    events.append(Event(
                        frame=frame_idx, timestamp_s=round(ts, 3),
                        event_type="ZONE_ALERT", track_id=track.track_id,
                        class_name=track.class_name, zone=zone.name,
                        confidence=round(track.confidence, 4),
                        needs_review=track.confidence < self.config.review_threshold))
                if zone.max_occupancy is not None and self.occupancy[zone.name] > zone.max_occupancy:
                    events.append(Event(
                        frame=frame_idx, timestamp_s=round(ts, 3),
                        event_type="OCCUPANCY_ALERT", track_id=track.track_id,
                        class_name=track.class_name, zone=zone.name,
                        confidence=round(track.confidence, 4),
                        needs_review=False))
            elif was_inside and not inside:
                state.zones_inside.discard(zone.name)
                self.occupancy[zone.name] = max(0, self.occupancy[zone.name] - 1)
                self._record_dwell(state, zone.name, frame_idx)
                events.append(Event(
                    frame=frame_idx, timestamp_s=round(ts, 3),
                    event_type="ZONE_EXIT", track_id=track.track_id,
                    class_name=track.class_name, zone=zone.name,
                    confidence=round(track.confidence, 4),
                    needs_review=track.confidence < self.config.review_threshold))
        return events

    def _record_dwell(self, state: TrackState, zone_name: str, frame_idx: int) -> None:
        entry = state.zone_entry_frame.pop(zone_name, None)
        if entry is not None and self.fps > 0:
            self.dwell_seconds.setdefault(state.track_id, {})[zone_name] = \
                round((frame_idx - entry) / self.fps, 3)

    def summary(self) -> dict:
        counts = self.log.counts()
        totals = {"IN": 0, "OUT": 0}
        for e in self.log.events:
            if e.event_type == "LINE_IN":
                totals["IN"] += 1
            elif e.event_type == "LINE_OUT":
                totals["OUT"] += 1
        return {
            "site": self.config.site_name,
            "totals": totals,
            "occupancy_now": dict(self.occupancy),
            "event_counts": counts,
            "total_events": len(self.log.events),
            "review_queue_size": len(self.log.review_queue()),
            "tracks_seen": len(self.states),
        }
