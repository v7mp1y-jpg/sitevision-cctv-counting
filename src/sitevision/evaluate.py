"""Evaluation against manual ground-truth counts.

A counter is only as good as its error report. This compares system
counts to human counts per clip and direction, and reports absolute
error, percentage error, and false events per hour. No accuracy claim
without the clip, the counter, and the conditions named.
"""
from __future__ import annotations


def evaluate_counts(system: dict[str, int], manual: dict[str, int],
                    duration_s: float, clip_name: str = "") -> dict:
    keys = sorted(set(system) | set(manual))
    per_key = {}
    total_abs_error = 0
    total_manual = 0
    for key in keys:
        # Counts are integral by contract (event-log tallies and human
        # counts); int() normalizes any float input to whole events.
        s, m = int(system.get(key, 0)), int(manual.get(key, 0))
        err = s - m
        total_abs_error += abs(err)
        total_manual += m
        per_key[key] = {
            "system": s, "manual": m, "error": err,
            "pct_error": round(abs(err) / m * 100, 2) if m else (0.0 if s == 0 else None),
        }
    hours = duration_s / 3600.0 if duration_s > 0 else 0.0
    return {
        "clip": clip_name,
        "duration_s": duration_s,
        "per_key": per_key,
        "total_abs_error": total_abs_error,
        "total_manual": total_manual,
        "overall_pct_error": round(total_abs_error / total_manual * 100, 2) if total_manual else None,
        "abs_error_per_hour": round(total_abs_error / hours, 2) if hours else None,
        "note": "Manual counts are ground truth for this clip only. Report camera angle, light, and crowd density with every number.",
    }


def fps_report(frame_times_ms: list[float], device: str, imgsz: int) -> dict:
    if not frame_times_ms:
        raise ValueError("frame_times_ms must not be empty")
    ordered = sorted(frame_times_ms)
    n = len(ordered)
    mean_ms = sum(ordered) / n
    # True median: average the two middle values on even counts.
    mid = n // 2
    median_ms = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
    return {
        "device": device, "imgsz": imgsz, "frames": n,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(median_ms, 2),
        "p95_ms": round(ordered[min(n - 1, int(n * 0.95))], 2),
        "fps_mean": round(1000.0 / mean_ms, 2) if mean_ms else None,
    }
