"""Geometry primitives for zones and counting lines.

Coordinates are normalized to [0, 1] frame space so a config survives
resolution changes. All functions are pure and unit-tested.
"""
from __future__ import annotations

Point = tuple[float, float]


def point_in_polygon(point: Point, polygon: list[Point]) -> bool:
    """Ray-casting point-in-polygon. Boundary counts as inside."""
    if len(polygon) < 3:
        raise ValueError("polygon needs at least 3 points")
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Boundary check: collinear and within segment bounds.
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-12 and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12 \
                and min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12:
            return True
        if (y1 > y) != (y2 > y):
            x_at_y = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_at_y:
                inside = not inside
    return inside


def side_of_line(point: Point, a: Point, b: Point) -> int:
    """+1 left of A->B, -1 right, 0 on the line."""
    cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    if abs(cross) < 1e-12:
        return 0
    return 1 if cross > 0 else -1


def segments_cross(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    """True if segment P1P2 crosses segment P3P4 (touching counts)."""
    d1 = side_of_line(p1, p3, p4)
    d2 = side_of_line(p2, p3, p4)
    d3 = side_of_line(p3, p1, p2)
    d4 = side_of_line(p4, p1, p2)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    # Collinear/touching cases.
    if d1 == 0 and _on_segment(p1, p3, p4):
        return True
    if d2 == 0 and _on_segment(p2, p3, p4):
        return True
    if d3 == 0 and _on_segment(p3, p1, p2):
        return True
    if d4 == 0 and _on_segment(p4, p1, p2):
        return True
    return False


def _on_segment(p: Point, a: Point, b: Point) -> bool:
    return (min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12)


def bbox_center(bbox: tuple[float, float, float, float]) -> Point:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_bottom_center(bbox: tuple[float, float, float, float]) -> Point:
    """Ground contact point. Better than center for zone/line logic."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
