"""Site configuration: zones, counting lines, classes, thresholds.

Config is JSON (YAML accepted when PyYAML is installed). Validation is
strict: a bad zone fails at startup with a clear message instead of
silently miscounting for a week.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

Point = tuple[float, float]

COCO_CLASSES = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
                "bus": 5, "truck": 7}


@dataclass
class Zone:
    name: str
    polygon: list[Point]
    alert_on_entry: bool = False
    max_occupancy: int | None = None


@dataclass
class CountingLine:
    name: str
    a: Point
    b: Point
    in_label: str = "IN"
    out_label: str = "OUT"


@dataclass
class SiteConfig:
    site_name: str = "site"
    classes: list[str] = field(default_factory=lambda: ["person", "car", "motorcycle", "bus", "truck"])
    confidence_threshold: float = 0.35
    review_threshold: float = 0.55  # below this, events go to human review
    zones: list[Zone] = field(default_factory=list)
    lines: list[CountingLine] = field(default_factory=list)
    min_track_frames: int = 3  # ignore tracks shorter than this (noise)

    def validate(self) -> "SiteConfig":
        # Resource caps: a hostile or corrupt config must fail fast instead
        # of exhausting memory or CPU at startup.
        if len(self.classes) > 16:
            raise ValueError("classes: at most 16 entries")
        if len(self.zones) > 64:
            raise ValueError("zones: at most 64 entries")
        if len(self.lines) > 64:
            raise ValueError("lines: at most 64 entries")
        if not self.classes:
            raise ValueError("classes must not be empty")
        unknown = [c for c in self.classes if c not in COCO_CLASSES]
        if unknown:
            raise ValueError(f"unknown COCO classes: {unknown}")
        if not 0.0 < self.confidence_threshold < 1.0:
            raise ValueError("confidence_threshold must be in (0, 1)")
        if not self.confidence_threshold <= self.review_threshold < 1.0:
            raise ValueError("review_threshold must be >= confidence_threshold and < 1")
        names = set()
        for zone in self.zones:
            if zone.name in names:
                raise ValueError(f"duplicate zone name: {zone.name}")
            names.add(zone.name)
            if len(zone.name) > 64:
                raise ValueError("zone name: at most 64 characters")
            if len(zone.polygon) < 3:
                raise ValueError(f"zone {zone.name}: polygon needs >= 3 points")
            if len(zone.polygon) > 256:
                raise ValueError(f"zone {zone.name}: polygon has at most 256 points")
            for p in zone.polygon:
                _check_point(p, f"zone {zone.name}")
            if zone.max_occupancy is not None and zone.max_occupancy < 0:
                raise ValueError(f"zone {zone.name}: max_occupancy must be >= 0")
        line_names = set()
        for line in self.lines:
            if line.name in line_names:
                raise ValueError(f"duplicate line name: {line.name}")
            line_names.add(line.name)
            _check_point(line.a, f"line {line.name}")
            _check_point(line.b, f"line {line.name}")
            if line.a == line.b:
                raise ValueError(f"line {line.name}: endpoints must differ")
        if self.min_track_frames < 1:
            raise ValueError("min_track_frames must be >= 1")
        return self


def _check_point(p: Point, where: str) -> None:
    if len(p) != 2 or not all(isinstance(v, (int, float)) for v in p):
        raise ValueError(f"{where}: point must be [x, y] numbers, got {p}")
    if not all(0.0 <= float(v) <= 1.0 for v in p):
        raise ValueError(f"{where}: coordinates must be normalized to [0, 1], got {p}")


MAX_CONFIG_BYTES = 1_000_000


def load_config(path: str | Path) -> SiteConfig:
    config_path = Path(path)
    if config_path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError("config file exceeds 1 MB limit")
    text = config_path.read_text()
    if config_path.suffix in (".yaml", ".yml"):
        import yaml  # optional dependency
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    cfg = SiteConfig(
        site_name=raw.get("site_name", "site"),
        classes=raw.get("classes", ["person", "car", "motorcycle", "bus", "truck"]),
        confidence_threshold=float(raw.get("confidence_threshold", 0.35)),
        review_threshold=float(raw.get("review_threshold", 0.55)),
        zones=[Zone(name=z["name"],
                    polygon=[(float(p[0]), float(p[1])) for p in z["polygon"]],
                    alert_on_entry=bool(z.get("alert_on_entry", False)),
                    max_occupancy=z.get("max_occupancy"))
               for z in raw.get("zones", [])],
        lines=[CountingLine(name=l["name"],
                            a=(float(l["a"][0]), float(l["a"][1])),
                            b=(float(l["b"][0]), float(l["b"][1])),
                            in_label=l.get("in_label", "IN"),
                            out_label=l.get("out_label", "OUT"))
               for l in raw.get("lines", [])],
        min_track_frames=int(raw.get("min_track_frames", 3)),
    )
    return cfg.validate()
