#!/usr/bin/env python3
"""Stage 3: draw the oriented object boxes on the provided occupancy grid map.

Outputs, per survey, in the results folder:
  <survey>_detections.png    map with oriented boxes and labels
  <survey>_detections.yaml   class, pose (map frame), dimensions, footprint corners
  <survey>_detections.json   same content as the YAML

Objects are not filtered by map cell value. Earlier versions dropped objects
that fell in unknown (grey) cells, which hid localization errors. Instead, the
cell type under each object centre is reported.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import GridMap

COLORS = {"Chair": (0, 170, 0), "Couch": (200, 60, 0), "Table": (0, 140, 255), "WC": (200, 0, 200),
          "Bathtub": (220, 160, 0), "Shelf": (0, 90, 200)}
SCALE = 2  # upsample the map so labels stay readable


def cell_type(gm, col, row):
    r, c = int(row), int(col)
    if not (0 <= r < gm.height and 0 <= c < gm.width):
        return "outside_map"
    v = gm.image[r, c]
    return "occupied" if v < 50 else "free" if v > 230 else "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey", required=True, help="Survey name used in output file names")
    ap.add_argument("--objects", required=True, help="objects.json from localize_objects.py")
    ap.add_argument("--map", required=True, help="Map YAML file (map_server format)")
    ap.add_argument("--out", default="results/challenge1", help="Results folder")
    args = ap.parse_args()

    gm = GridMap(Path(args.map).expanduser())
    objects = json.loads(Path(args.objects).expanduser().read_text())["objects"]
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    canvas = cv2.cvtColor(gm.image, cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(canvas, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)

    records, where = [], {}
    for o in objects:
        px = gm.world_to_pixel(o["footprint_corners"])
        centre_px = gm.world_to_pixel(o["pose"]["position"][:2])[0]
        kind = cell_type(gm, *centre_px)
        where[kind] = where.get(kind, 0) + 1

        color = COLORS.get(o["class"], (0, 0, 255))
        poly = np.round(px * SCALE).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
        cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
        # Heading tick from the centre towards the box's length axis
        yaw = o["pose"]["yaw"]
        tip = np.array(o["pose"]["position"][:2]) + 0.5 * o["dimensions"]["length"] * np.array([np.cos(yaw), np.sin(yaw)])
        c0 = np.round(centre_px * SCALE).astype(int)
        c1 = np.round(gm.world_to_pixel(tip)[0] * SCALE).astype(int)
        cv2.line(canvas, tuple(c0), tuple(c1), color, 1, cv2.LINE_AA)
        label = f"{o['class']} {o['id']}"
        org = (int(poly[:, 0].min()), int(poly[:, 1].min()) - 4)
        cv2.putText(canvas, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        records.append({
            "id": o["id"],
            "class": o["class"],
            "source": o.get("source", "unknown"),
            "lookalike_share": o.get("lookalike_share"),
            "confidence": o["confidence"],
            "num_observations": o["num_observations"],
            "pose": {
                "frame": "map",
                "position": o["pose"]["position"],
                "yaw_rad": o["pose"]["yaw"],
                "orientation_xyzw": o["pose"]["orientation"],
            },
            "dimensions_m": o["dimensions"],
            "footprint_corners_map": o["footprint_corners"],
            "footprint_corners_px": [[round(float(c), 1), round(float(r), 1)] for c, r in px],
            "map_cell_at_centre": kind,
        })

    # Legend
    y = 20
    for cls in sorted({r["class"] for r in records}):
        n = sum(r["class"] == cls for r in records)
        cv2.rectangle(canvas, (10, y - 12), (26, y + 2), COLORS.get(cls, (0, 0, 255)), -1)
        cv2.putText(canvas, f"{cls} x{n}", (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        y += 22

    doc = {
        "survey": args.survey,
        "map": {"yaml": Path(args.map).name, "resolution": gm.resolution,
                "origin": gm.origin.tolist(), "width_px": gm.width, "height_px": gm.height},
        "num_detections": len(records),
        "detections": records,
    }
    cv2.imwrite(str(out / f"{args.survey}_detections.png"), canvas)
    (out / f"{args.survey}_detections.json").write_text(json.dumps(doc, indent=2))
    (out / f"{args.survey}_detections.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"[DONE] {args.survey}: {len(records)} objects drawn; centre cells {where} -> {out}")


if __name__ == "__main__":
    main()
