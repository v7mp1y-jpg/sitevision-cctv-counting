"""Counting engine: line crossings, zone occupancy, dwell, alerts.

Rules that separate a counter from a demo:
- A track must live at least min_track_frames before it can count. Line
  sides are still tracked while a track is immature, so a crossing that
  completes around the maturity boundary counts at the first mature
  observation instead of being silently dropped.
- Each track crosses a line once per direction change, deduplicated by
  remembering the last confirmed side. Jitter on the line cannot recount.
- A crossing counts only when the movement segment from the last point
  on the confirmed side to the current point truly intersects the
  counting segment. Walking around a line endpoint never counts.
- Zone entry/exit uses the ground contact point (bbox bottom center).
- Low-confidence crossings are flagged needs_review, not hidden.
- State is bounded: a track absent beyond the grace budget is pruned
  (its dwell folded into per-zone archive totals), so a 24/7 stream
  does not accumulate per-track state forever.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import SiteConfig
from .events import Event, EventLog
from .geometry import bbox_bottom_center, point_in_polygon, segments_cross
from .tracker import Track


@dataclass
class TrackState:
    track_id: int
    class_name: str
    first_frame: int
    last_point: tuple[float, float] | None = None
    line_sides: dict[str, int] = field(default_factory=dict)
    line_pending: dict[str, tuple[int, int]] = field(default_factory=dict)  # line -> (side, frames)
    # Last point observed clearly on the confirmed side of each line. The
    # movement segment anchor -> current point is what gets tested against
    # the counting segment, so endpoint walk-arounds cannot count.
    line_anchor: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Crossings confirmed while the track was immature, emitted at the
    # first mature observation. line -> directions in order.
    deferred_crossings: dict[str, list[str]] = field(default_factory=dict)
    zones_inside: set[str] = field(default_factory=set)
    zone_entry_frame: dict[str, int] = field(default_factory=dict)
    counted_lines: dict[str, str] = field(default_factory=dict)  # line -> last direction
    absent_frames: int = 0
    last_confidence: float = 1.0


class CountingEngine:
    def __init__(self, config: SiteConfig, fps: float = 25.0, grace_frames: int = 15):
        self.config = config.validate()
        if not (isinstance(fps, (int, float)) and not isinstance(fps, bool)
                and math.isfinite(fps) and fps > 0):
            raise ValueError(f"fps must be a finite positive number, got {fps!r}")
        self.fps = float(fps)
        # A track missing for a few frames (occlusion, detector flicker) is
        # not gone. Zone occupancy closes only after grace_frames absent,
        # matching the tracker budget, or at finalize().
        self.grace_frames = grace_frames
        self.log = EventLog()
        self.states: dict[int, TrackState] = {}
        self.occupancy: dict[str, int] = {z.name: 0 for z in config.zones}
        # Dwell accumulates across repeat visits to the same zone.
        self.dwell_seconds: dict[int, dict[str, float]] = {}
        self.dwell_visits: dict[int, dict[str, int]] = {}
        # When a track's state is pruned, its dwell folds into these
        # per-zone archive totals so retention stays bounded on long
        # streams without losing the aggregate numbers.
        self.dwell_archive: dict[str, dict[str, float]] = {}
        self._tracks_seen_total = 0
        # Incremental summary counters: summary() and the annotation path
        # read these in O(1) instead of rescanning the whole event log
        # every frame.
        self._totals = {"IN": 0, "OUT": 0}
        self._line_totals: dict[str, dict[str, int]] = {
            line.name: {line.in_label: 0, line.out_label: 0}
            for line in self.config.lines}
        self._event_counts: dict[str, int] = {}
        self._review_count = 0

    def _emit(self, events: list[Event]) -> None:
        """Append events to the log and update the O(1) summary counters."""
        for e in events:
            self.log.add(e)
            key = f"{e.line or e.zone}:{e.event_type}:{e.class_name}"
            self._event_counts[key] = self._event_counts.get(key, 0) + 1
            if e.needs_review:
                self._review_count += 1
            if e.event_type == "LINE_IN":
                self._totals["IN"] += 1
            elif e.event_type == "LINE_OUT":
                self._totals["OUT"] += 1
            if e.event_type in ("LINE_IN", "LINE_OUT") and e.line in self._line_totals:
                line = next(l for l in self.config.lines if l.name == e.line)
                label = line.in_label if e.event_type == "LINE_IN" else line.out_label
                self._line_totals[e.line][label] += 1

    def totals(self) -> dict:
        """Current IN/OUT totals in O(1). Used by the annotation path."""
        return dict(self._totals)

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
                self._tracks_seen_total += 1
            point = bbox_bottom_center(track.bbox)
            state.absent_frames = 0
            state.last_confidence = track.confidence
            state.class_name = track.class_name
            mature = track.age_frames >= self.config.min_track_frames
            if mature:
                # Crossings confirmed before maturity register now, at the
                # first mature observation, instead of being dropped.
                new_events.extend(self._flush_deferred(frame_idx, ts, track, state))
                new_events.extend(self._check_lines(frame_idx, ts, track, state, point, emit=True))
                new_events.extend(self._check_zones(frame_idx, ts, track, state, point))
            else:
                # Track line sides while immature so the origin side and
                # any completed crossing are known at maturity.
                self._check_lines(frame_idx, ts, track, state, point, emit=False)
            state.last_point = point
        # Tracks absent beyond the grace budget while inside a zone: close
        # occupancy with a review-flagged exit. The track was lost, so the
        # exit is inferred, never presented as observed. Once its zones
        # are closed and the grace budget is spent, prune the state so
        # long streams keep bounded memory; a track that reappears under
        # the same ID afterwards starts fresh, exactly like a new track.
        for tid, state in list(self.states.items()):
            if tid not in seen_ids:
                state.absent_frames += 1
                if state.absent_frames > self.grace_frames and state.zones_inside:
                    new_events.extend(self._close_zones(frame_idx, ts, state, inferred=True))
                if state.absent_frames > self.grace_frames and not state.zones_inside:
                    self._prune_state(tid)
        self._emit(new_events)
        return new_events

    def _prune_state(self, track_id: int) -> None:
        """Drop a dead track's state, folding its dwell into the archive."""
        self.states.pop(track_id, None)
        dwell = self.dwell_seconds.pop(track_id, {})
        visits = self.dwell_visits.pop(track_id, {})
        for zone_name, seconds in dwell.items():
            archive = self.dwell_archive.setdefault(
                zone_name, {"total_seconds": 0.0, "visits": 0})
            archive["total_seconds"] = round(archive["total_seconds"] + seconds, 3)
            archive["visits"] += visits.get(zone_name, 0)

    def _flush_deferred(self, frame_idx, ts, track, state) -> list[Event]:
        events = []
        for line_name, directions in state.deferred_crossings.items():
            for direction in directions:
                state.counted_lines[line_name] = direction
                events.append(Event(
                    frame=frame_idx, timestamp_s=round(ts, 3),
                    event_type=direction, track_id=track.track_id,
                    class_name=track.class_name, line=line_name,
                    confidence=round(track.confidence, 4),
                    needs_review=track.confidence < self.config.review_threshold))
        state.deferred_crossings.clear()
        return events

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
        """Close all open zone occupancy at end of video.

        Idempotent: a second call finds no open zones and returns [].
        Deferred crossings of tracks that never matured are discarded,
        matching the rule that a track must live min_track_frames to count.
        """
        ts = frame_idx / self.fps if self.fps > 0 else 0.0
        events: list[Event] = []
        for state in self.states.values():
            if state.zones_inside:
                events.extend(self._close_zones(frame_idx, ts, state, inferred=True))
        self._emit(events)
        return events

    # Hysteresis: a crossing counts only when the track is clearly beyond
    # the line (signed distance past the band) for CONFIRM_FRAMES in a row.
    # A person loitering on the line jitters inside the band and never counts.
    # LINE_BAND is a perpendicular distance in normalized coordinates, so
    # on non-square frames it spans more pixels horizontally than
    # vertically (25.6 px vs 14.4 px at 1280x720); diagonal lines get a
    # slightly skewed dead band. Accepted approximation for doorway-style
    # lines; a pixel-space band would need frame dimensions in the engine.
    LINE_BAND = 0.02
    CONFIRM_FRAMES = 2

    def _check_lines(self, frame_idx, ts, track, state, point, emit: bool = True) -> list[Event]:
        events = []
        if state.last_point is None:
            # First observation: establish pending state from this point so
            # the origin side can confirm from frame one.
            state.last_point = point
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
            if confirmed != 0 and raw_side == confirmed:
                # Still clearly on the confirmed side: refresh the anchor
                # so the crossing test starts from the latest origin point.
                state.line_anchor[line.name] = point
            pending_side, pending_frames = state.line_pending.get(line.name, (0, 0))
            pending_frames = pending_frames + 1 if pending_side == raw_side else 1
            state.line_pending[line.name] = (raw_side, pending_frames)
            if pending_frames < self.CONFIRM_FRAMES:
                continue
            if confirmed == 0:
                state.line_sides[line.name] = raw_side  # first stable side: no count
                state.line_anchor[line.name] = point
                continue
            if raw_side != confirmed:
                # True-crossing test: the movement segment from the last
                # point on the confirmed side to the current point must
                # intersect the counting segment itself. Walking around
                # an endpoint changes the side without intersecting the
                # segment and never counts; the confirmed side still
                # updates so a later genuine return crossing counts.
                anchor = state.line_anchor.get(line.name, state.last_point)
                crossed = segments_cross(anchor, point, line.a, line.b)
                direction = "LINE_IN" if raw_side > 0 else "LINE_OUT"
                state.line_sides[line.name] = raw_side
                state.line_anchor[line.name] = point
                if crossed:
                    if emit:
                        state.counted_lines[line.name] = direction
                        events.append(Event(
                            frame=frame_idx, timestamp_s=round(ts, 3),
                            event_type=direction, track_id=track.track_id,
                            class_name=track.class_name, line=line.name,
                            confidence=round(track.confidence, 4),
                            needs_review=track.confidence < self.config.review_threshold))
                    else:
                        state.deferred_crossings.setdefault(line.name, []).append(direction)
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
                        # The alert inherits the entrant's review status: a
                        # low-confidence entrant who trips the cap produces
                        # a flagged alert, not a silently trusted one.
                        needs_review=track.confidence < self.config.review_threshold))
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
            # Accumulate across repeat visits; a second stay adds to the
            # first instead of replacing it.
            per_track = self.dwell_seconds.setdefault(state.track_id, {})
            per_track[zone_name] = round(
                per_track.get(zone_name, 0.0) + (frame_idx - entry) / self.fps, 3)
            visits = self.dwell_visits.setdefault(state.track_id, {})
            visits[zone_name] = visits.get(zone_name, 0) + 1

    def summary(self) -> dict:
        # O(1) in the number of events: counters are maintained in _emit.
        # tracks_seen counts every track ever created, not just the ones
        # whose state is still retained after pruning.
        return {
            "site": self.config.site_name,
            "totals": dict(self._totals),
            "line_totals": {name: dict(v) for name, v in self._line_totals.items()},
            "occupancy_now": dict(self.occupancy),
            "event_counts": dict(self._event_counts),
            "total_events": len(self.log.events),
            "review_queue_size": self._review_count,
            "tracks_seen": self._tracks_seen_total,
        }
