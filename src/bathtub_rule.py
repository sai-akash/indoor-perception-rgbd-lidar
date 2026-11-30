#!/usr/bin/env python3
"""Geometric bathtub detector from the Livox LiDAR point clouds.

Why a separate rule: COCO detectors have no bathtub class, and the ZED camera
is nearly blind to a glossy white tub (stereo matching needs texture: on the
bathroom survey's tub panel it returns ~100x fewer depth points than on a
plain wall). The LiDAR does not need texture.

Seen from a sensor 21.5 cm above the floor, a bathtub's side panel is:
  - solid down to the floor (no gap underneath, unlike a couch on legs),
  - topped by a rim at 0.4-0.7 m,
  - with nothing above the rim at that spot (a wall would continue upwards),
  - long and continuous (at least 1.2 m).
Behind the panel lies the basin, and then a wall.

Steps:
  1. Accumulate all LiDAR points in the map frame into 5 cm cells x 5 cm heights.
     Only points 0.8-5 m from the sensor are used, so the space above a 0.7 m
     rim is always inside the LiDAR's field of view (up to 52 deg elevation).
  2. Mark "panel" cells: enough points, some near the floor, almost none above
     0.75 m, and the top of the points between 0.4 and 0.7 m.
  3. Keep connected panel structures that are long and continuous.
  4. Find the room side of the panel from the map (free space), and extend
     from the panel away from the room until a tall structure (the wall behind
     the tub) is reached. Most of the panel must find that wall within
     MAX_DEPTH, and the median basin depth must be at least MIN_DEPTH: a
     shallower structure is a ledge or a low cabinet.
  5. Fit an oriented rectangle to the panel plus the basin.

Writes bathtubs.json in the output folder, in the same object format as
localize_objects.py, with "source": "lidar_shape_rule".
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import sensor_msgs_py.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2

from common import MAP_FRAME, GridMap, load_tf_buffer, read_bag, stamp_ns

CELL, ZBIN, NZ = 0.05, 0.05, 48      # 5 cm cells, heights up to 2.4 m
RANGE = (0.8, 5.0)                   # sensor distances used (m)
MIN_POINTS = 30                      # points needed to judge a cell
RIM = (0.4, 0.7)                     # rim height band (m)
LOW_Z, HIGH_Z = 0.25, 0.75           # "near the floor" / "above the rim" limits (m)
MIN_LENGTH, MAX_LENGTH = 1.2, 2.5    # panel length (m)
MIN_FILL = 0.6                       # share of the panel length covered by cells
MIN_DEPTH, MAX_DEPTH = 0.5, 1.0      # basin depth from panel to wall (m), measured to the wall cells
PANEL_SKIP = 0.15                    # start the basin search past the panel's own map line (m)
MIN_BACKED = 0.6                     # share of panel cells that must find a wall behind


def accumulate(bag, grid, stride):
    tf = load_tf_buffer(bag)
    x0, y0 = grid.origin[:2]
    nx = int(grid.width * grid.resolution / CELL) + 1
    ny = int(grid.height * grid.resolution / CELL) + 1
    H = np.zeros((ny, nx, NZ), np.int32)
    for i, (_, msg, _) in enumerate(read_bag(bag, {"/livox/lidar": PointCloud2})):
        if i % stride:
            continue
        T = tf.lookup(MAP_FRAME, msg.header.frame_id, stamp_ns(msg.header))
        if T is None:
            continue
        s = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        p = np.stack([s["x"], s["y"], s["z"]], 1).astype(float)
        r = np.linalg.norm(p, axis=1)
        q = p[(r > RANGE[0]) & (r < RANGE[1])] @ T[:3, :3].T + T[:3, 3]
        ix = ((q[:, 0] - x0) / CELL).astype(int)
        iy = ((q[:, 1] - y0) / CELL).astype(int)
        iz = np.floor(q[:, 2] / ZBIN).astype(int)
        k = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < NZ)
        np.add.at(H, (iy[k], ix[k], iz[k]), 1)
    return H


def cell_features(H):
    z = (np.arange(NZ) + 0.5) * ZBIN
    tot = H.sum(2)
    low = H[:, :, (z > 0.05) & (z < LOW_Z)].sum(2)
    high = H[:, :, z > HIGH_Z].sum(2)
    cum = np.cumsum(H, 2)
    top = z[np.argmax(cum >= 0.97 * np.maximum(tot, 1)[..., None], axis=2)]
    seen = tot >= MIN_POINTS
    panel = seen & (low >= 0.05 * tot) & (high <= 0.03 * tot) & (top >= RIM[0]) & (top <= RIM[1])
    tall = seen & (high > 0.1 * tot) & (top > 1.0)
    return panel, tall, top


def detect(H, grid):
    x0, y0 = grid.origin[:2]
    panel, tall, top = cell_features(H)
    centre = lambda ij: np.array([x0 + (ij[1] + 0.5) * CELL, y0 + (ij[0] + 0.5) * CELL])
    to_cell = lambda xy: (int((xy[1] - y0) / CELL), int((xy[0] - x0) / CELL))
    walls = grid.wall_mask()

    def map_kind(xy):
        c, r = grid.world_to_pixel(xy)[0].astype(int)
        if not (0 <= r < grid.height and 0 <= c < grid.width):
            return "outside"
        v = grid.image[r, c]
        return "occupied" if v < 50 else "free" if v > 230 else "unknown"

    def blocked(xy):
        i, j = to_cell(xy)
        if not (0 <= i < tall.shape[0] and 0 <= j < tall.shape[1]):
            return True
        c, r = grid.world_to_pixel(xy)[0].astype(int)
        on_wall = 0 <= r < grid.height and 0 <= c < grid.width and walls[r, c]
        return tall[i, j] or on_wall

    n, labels = cv2.connectedComponents(cv2.dilate(panel.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    tubs = []
    for lab in range(1, n):
        cells = np.argwhere(panel & (labels == lab))
        if len(cells) < 5:
            continue
        xy = np.array([centre(c) for c in cells])
        (_, _), (a, b), ang = cv2.minAreaRect((xy * 1000).astype(np.float32))
        length = max(a, b) / 1000
        if not (MIN_LENGTH <= length <= MAX_LENGTH) or len(cells) < MIN_FILL * length / CELL:
            continue
        # Panel axis and normal
        theta = math.radians(ang) + (0 if a >= b else math.pi / 2)
        u = np.array([math.cos(theta), math.sin(theta)])
        nrm = np.array([-u[1], u[0]])
        # The room is on the free side; the basin is on the other side.
        votes = sum((map_kind(p + 0.3 * nrm) == "free") - (map_kind(p - 0.3 * nrm) == "free") for p in xy[::3])
        into_basin = -nrm if votes > 0 else nrm
        step = 0.025
        basin, depths = [], []
        for p in xy:
            for k in range(round(PANEL_SKIP / step), round(MAX_DEPTH / step) + 1):
                q = p + into_basin * k * step
                if blocked(q):
                    depths.append(k * step)
                    break
                basin.append(q)
        if len(depths) < MIN_BACKED * len(xy):
            continue  # no wall behind most of the panel: free-standing, not a tub
        depth = float(np.median(depths))
        if depth < MIN_DEPTH:
            continue  # too shallow for a basin: a ledge or low cabinet
        pts = np.vstack([xy] + ([np.array(basin)] if basin else []))
        (cx, cy), (w, l), ang2 = cv2.minAreaRect((pts * 1000).astype(np.float32))
        w, l = w / 1000, l / 1000
        yaw = math.radians(ang2)
        if w < l:
            w, l, yaw = l, w, yaw + math.pi / 2
        yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
        rim = float(np.median([top[c[0], c[1]] for c in cells]))
        fill = min(1.0, len(cells) * CELL / length)
        tubs.append({
            "class": "Bathtub",
            "confidence": round(fill, 3),
            "num_observations": int(len(cells)),
            "source": "lidar_shape_rule",
            "pose": {"position": [round(cx / 1000, 3), round(cy / 1000, 3), round(rim / 2, 3)],
                     "yaw": round(yaw, 4),
                     "orientation": [0.0, 0.0, round(math.sin(yaw / 2), 4), round(math.cos(yaw / 2), 4)]},
            "dimensions": {"length": round(w, 3), "width": round(l, 3), "height": round(rim, 3)},
            "rule": {"panel_length_m": round(length, 3), "panel_cells": int(len(cells)),
                     "basin_depth_m": round(depth, 3), "rim_height_m": round(rim, 3)},
        })
        print(f"[INFO] bathtub candidate at ({cx / 1000:.2f}, {cy / 1000:.2f}): panel {length:.2f} m, "
              f"basin {depth:.2f} m, rim {rim:.2f} m, box {w:.2f} x {l:.2f} m")
    return tubs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--map", required=True, help="Map YAML of the survey")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2, help="Use every Nth LiDAR cloud")
    ap.add_argument("--reuse-grid", action="store_true", help="Reuse lidar_grid.npz from a previous run")
    args = ap.parse_args()

    grid = GridMap(Path(args.map).expanduser())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "lidar_grid.npz"
    if args.reuse_grid and cache.exists():
        H = np.load(cache)["H"]
    else:
        H = accumulate(Path(args.bag).expanduser(), grid, args.stride)
        np.savez_compressed(cache, H=H)
    tubs = detect(H, grid)
    (out / "bathtubs.json").write_text(json.dumps({"frame": MAP_FRAME, "objects": tubs}, indent=2))
    print(f"[DONE] {len(tubs)} bathtub(s) -> {out / 'bathtubs.json'}")


if __name__ == "__main__":
    main()
