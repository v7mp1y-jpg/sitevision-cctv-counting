"""Render demo visuals: annotated scene frames and an occupancy chart.

Editorial style per project standard: off-white ground, ink text, one
accent. No gradients, no stock template look.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import CountingLine, SiteConfig, Zone
from .demo import FRAMES, scene_detections
from .pipeline import Pipeline

W, H = 960, 640
INK = (24, 24, 28)
ACCENT = (196, 64, 32)
GREEN = (22, 128, 84)
MUTED = (110, 110, 118)
GROUND = (247, 245, 240)


def _font(size: int):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(out_dir: str | Path) -> dict:
    config = SiteConfig(
        site_name="retail_entry_demo", classes=["person"],
        zones=[Zone("shop_floor", [(0.05, 0.45), (0.95, 0.45), (0.95, 0.98), (0.05, 0.98)],
                    max_occupancy=25)],
        lines=[CountingLine("entrance", (0.05, 0.5), (0.95, 0.5))],
        min_track_frames=3)
    pipeline = Pipeline(config, fps=10.0)
    snapshots = {}
    occupancy = []
    for frame in range(FRAMES):
        tracks, _ = pipeline.process_detections(frame, scene_detections(frame))
        occupancy.append(pipeline.engine.occupancy["shop_floor"])
        if frame in (20, 40, 55):
            snapshots[frame] = ([(t.track_id, t.bbox, t.confidence) for t in tracks],
                                dict(pipeline.engine.summary()["totals"]),
                                pipeline.engine.occupancy["shop_floor"])
    pipeline.engine.finalize(FRAMES)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for frame, (tracks, totals, occ) in snapshots.items():
        img = Image.new("RGB", (W, H), GROUND)
        d = ImageDraw.Draw(img)
        # Zone and line
        zx = [(int(x * W), int(y * H)) for x, y in config.zones[0].polygon]
        d.polygon(zx, outline=ACCENT, width=3)
        d.line([(int(0.05 * W), int(0.5 * H)), (int(0.95 * W), int(0.5 * H))], fill=INK, width=3)
        d.text((int(0.70 * W), int(0.5 * H) - 24), "ENTRANCE LINE", font=_font(15), fill=INK)
        d.text((int(0.05 * W) + 6, int(0.95 * H)), f"SHOP FLOOR  occupancy {occ}",
               font=_font(15), fill=ACCENT)
        for tid, bbox, conf in tracks:
            x1, y1, x2, y2 = [int(v * s) for v, s in zip(bbox, (W, H, W, H))]
            y1c, y2c = max(2, y1), min(H - 2, y2)
            d.rectangle([x1, y1c, x2, y2c], outline=GREEN, width=3)
            d.ellipse([x1 + 8, y1c + 6, x2 - 8, y1c + 30], outline=GREEN, width=2)
            label_y = y1c + 34 if y1 < 70 else y1c - 20
            d.text((x1, label_y), f"person #{tid} {conf:.2f}", font=_font(13), fill=GREEN)
        d.rectangle([16, 12, 330, 78], fill=GROUND, outline=INK, width=1)
        d.text((24, 18), f"SiteVision  frame {frame}", font=_font(22), fill=INK)
        d.text((24, 48), f"IN {totals['IN']}   OUT {totals['OUT']}", font=_font(20), fill=INK)
        p = out / f"demo_frame_{frame}.png"
        img.save(p)
        paths[f"frame_{frame}"] = str(p)

    # Occupancy chart
    cw, ch = 960, 360
    img = Image.new("RGB", (cw, ch), GROUND)
    d = ImageDraw.Draw(img)
    d.text((24, 16), "Shop floor occupancy over time (scripted demo)", font=_font(19), fill=INK)
    left, right, top, bottom = 60, cw - 30, 60, ch - 50
    d.line([(left, bottom), (right, bottom)], fill=INK, width=2)
    d.line([(left, top), (left, bottom)], fill=INK, width=2)
    peak = max(occupancy) or 1
    pts = []
    for i, v in enumerate(occupancy):
        x = left + (right - left) * i / max(1, len(occupancy) - 1)
        y = bottom - (bottom - top) * v / (peak + 0.5)
        pts.append((x, y))
    d.line(pts, fill=ACCENT, width=3)
    for x, y in pts[::10]:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=ACCENT)
    d.text((left, bottom + 10), "frame 0", font=_font(13), fill=MUTED)
    d.text((right - 70, bottom + 10), f"frame {len(occupancy) - 1}", font=_font(13), fill=MUTED)
    d.text((8, top), str(peak), font=_font(14), fill=MUTED)
    p = out / "occupancy_chart.png"
    img.save(p)
    paths["occupancy_chart"] = str(p)
    return paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(render(root / "assets"), indent=2))
