"""Event log: every count and alert is a row, not a print statement.

Events export to CSV and SQLite with the same schema. Low-confidence
events are flagged for human review instead of being silently trusted
or silently dropped.
"""
from __future__ import annotations

import csv
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

EVENT_TYPES = {"LINE_IN", "LINE_OUT", "ZONE_ENTER", "ZONE_EXIT",
               "ZONE_ALERT", "OCCUPANCY_ALERT"}


def _csv_safe(value):
    """Neutralize spreadsheet formula injection in exported cells.

    Zone and line names come from user config; a name starting with
    =, +, -, or @ would execute as a formula when the CSV is opened
    in a spreadsheet. Prefixing a quote forces text interpretation.
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


@dataclass
class Event:
    frame: int
    timestamp_s: float
    event_type: str
    track_id: int
    class_name: str
    zone: str = ""
    line: str = ""
    confidence: float = 1.0
    needs_review: bool = False

    def validate(self) -> "Event":
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event_type: {self.event_type}")
        if self.frame < 0 or self.timestamp_s < 0:
            raise ValueError("frame and timestamp_s must be >= 0")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        return self


class EventLog:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def add(self, event: Event) -> Event:
        self.events.append(event.validate())
        return event

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            key = f"{e.line or e.zone}:{e.event_type}:{e.class_name}"
            out[key] = out.get(key, 0) + 1
        return out

    def review_queue(self) -> list[Event]:
        return [e for e in self.events if e.needs_review]

    def to_csv(self, path: str | Path) -> None:
        fields = list(Event.__dataclass_fields__.keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for e in self.events:
                writer.writerow({k: _csv_safe(v) for k, v in asdict(e).items()})

    def to_sqlite(self, path: str | Path) -> None:
        # Idempotent like the CSV overwrite: clear and rewrite inside one
        # transaction, so re-exporting the same log to the same path can
        # never duplicate rows.
        conn = sqlite3.connect(path)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS events ("
                    "frame INTEGER, timestamp_s REAL, event_type TEXT, track_id INTEGER,"
                    "class_name TEXT, zone TEXT, line TEXT, confidence REAL, needs_review INTEGER)")
                conn.execute("DELETE FROM events")
                conn.executemany(
                    "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)",
                    [(e.frame, e.timestamp_s, e.event_type, e.track_id, e.class_name,
                      e.zone, e.line, e.confidence, int(e.needs_review)) for e in self.events])
        finally:
            conn.close()
