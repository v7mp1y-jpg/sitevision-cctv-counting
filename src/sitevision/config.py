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
    """A counting segment from A to B.

    Direction convention: a crossing that ends on the left of A->B
    (positive side) counts as IN and is reported under in_label; a
    crossing ending on the right counts as OUT under out_label. To flip
    which physical direction is "in", swap the endpoints. The labels
    name the two directions in per-line report totals; they do not
    change the geometry.
    """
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
        # Structural checks first: malformed shapes must fail with a
        # clear ValueError here, not a raw TypeError/AttributeError from
        # deep inside a len() or attribute access.
        for field_name in ("classes", "zones", "lines"):
            if not isinstance(getattr(self, field_name), (list, tuple)):
                raise ValueError(f"{field_name}: must be a list")
        for zone in self.zones:
            if not isinstance(zone, Zone):
                raise ValueError(f"zones: entries must be Zone objects, got {zone!r}")
            if not isinstance(zone.polygon, (list, tuple)):
                raise ValueError(f"zone {zone.name}: polygon must be a list of points")
        for line in self.lines:
            if not isinstance(line, CountingLine):
                raise ValueError(f"lines: entries must be CountingLine objects, got {line!r}")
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
            if not isinstance(zone.name, str) or not zone.name:
                raise ValueError(f"zone name must be a non-empty string, got {zone.name!r}")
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
            if not isinstance(line.name, str) or not line.name:
                raise ValueError(f"line name must be a non-empty string, got {line.name!r}")
            if len(line.name) > 64:
                raise ValueError("line name: at most 64 characters")
            if line.name in line_names:
                raise ValueError(f"duplicate line name: {line.name}")
            line_names.add(line.name)
            for label_name, label in (("in_label", line.in_label),
                                      ("out_label", line.out_label)):
                if not isinstance(label, str) or not label or len(label) > 64:
                    raise ValueError(
                        f"line {line.name}: {label_name} must be a non-empty "
                        f"string of at most 64 characters")
            if line.in_label == line.out_label:
                raise ValueError(
                    f"line {line.name}: in_label and out_label must differ")
            _check_point(line.a, f"line {line.name}")
            _check_point(line.b, f"line {line.name}")
            if line.a == line.b:
                raise ValueError(f"line {line.name}: endpoints must differ")
        if isinstance(self.min_track_frames, bool) or \
                not isinstance(self.min_track_frames, int) or self.min_track_frames < 1:
            raise ValueError("min_track_frames must be an integer >= 1")
        return self


def _check_point(p: Point, where: str) -> None:
    if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in p):
        raise ValueError(f"{where}: point must be [x, y] numbers, got {p!r}")
    if not all(0.0 <= float(v) <= 1.0 for v in p):
        raise ValueError(f"{where}: coordinates must be normalized to [0, 1], got {p!r}")


MAX_CONFIG_BYTES = 1_000_000


def _require_mapping(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: must be an object, got {type(value).__name__}")
    return value


def _require_list(value, where: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{where}: must be a list, got {type(value).__name__}")
    return value


def _as_number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: must be a number, got {value!r}")
    return float(value)


def _as_int(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: must be an integer, got {value!r}")
    return value


def _as_str(value, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where}: must be a string, got {value!r}")
    return value


def _parse_point(value, where: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where}: point must be [x, y], got {value!r}")
    return (_as_number(value[0], f"{where}[0]"), _as_number(value[1], f"{where}[1]"))


def load_config(path: str | Path) -> SiteConfig:
    config_path = Path(path)
    if config_path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError("config file exceeds 1 MB limit")
    text = config_path.read_text()
    if config_path.suffix in (".yaml", ".yml"):
        import yaml  # optional dependency
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"config: invalid YAML: {exc}") from exc
    else:
        raw = json.loads(text)  # JSONDecodeError is a ValueError
    # Every structural malformation raises ValueError naming the path,
    # so callers catching ValueError see all config failures.
    raw = _require_mapping(raw, "config root")

    zones = []
    for i, entry in enumerate(_require_list(raw.get("zones", []), "zones")):
        where = f"zones[{i}]"
        entry = _require_mapping(entry, where)
        if "name" not in entry or "polygon" not in entry:
            raise ValueError(f"{where}: requires 'name' and 'polygon'")
        polygon = [_parse_point(p, f"{where}.polygon[{j}]")
                   for j, p in enumerate(_require_list(entry["polygon"], f"{where}.polygon"))]
        max_occupancy = entry.get("max_occupancy")
        zones.append(Zone(
            name=_as_str(entry["name"], f"{where}.name"),
            polygon=polygon,
            alert_on_entry=bool(entry.get("alert_on_entry", False)),
            max_occupancy=None if max_occupancy is None
            else _as_int(max_occupancy, f"{where}.max_occupancy")))

    lines = []
    for i, entry in enumerate(_require_list(raw.get("lines", []), "lines")):
        where = f"lines[{i}]"
        entry = _require_mapping(entry, where)
        for key in ("name", "a", "b"):
            if key not in entry:
                raise ValueError(f"{where}: requires '{key}'")
        lines.append(CountingLine(
            name=_as_str(entry["name"], f"{where}.name"),
            a=_parse_point(entry["a"], f"{where}.a"),
            b=_parse_point(entry["b"], f"{where}.b"),
            in_label=_as_str(entry.get("in_label", "IN"), f"{where}.in_label"),
            out_label=_as_str(entry.get("out_label", "OUT"), f"{where}.out_label")))

    classes = [_as_str(c, f"classes[{i}]")
               for i, c in enumerate(_require_list(
                   raw.get("classes", ["person", "car", "motorcycle", "bus", "truck"]),
                   "classes"))]
    cfg = SiteConfig(
        site_name=_as_str(raw.get("site_name", "site"), "site_name"),
        classes=classes,
        confidence_threshold=_as_number(raw.get("confidence_threshold", 0.35),
                                        "confidence_threshold"),
        review_threshold=_as_number(raw.get("review_threshold", 0.55),
                                    "review_threshold"),
        zones=zones,
        lines=lines,
        min_track_frames=_as_int(raw.get("min_track_frames", 3), "min_track_frames"),
    )
    return cfg.validate()
