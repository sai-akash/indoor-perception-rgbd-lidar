#!/usr/bin/env python3
"""Build a map_server occupancy grid from the 2D laser scans of part of a bag.

Used for Challenge 3. Only one survey per environment was available, so each
recording is split in time into two partial surveys (for example at the
2.5-minute recording pause in the office bag). Each part becomes its own map.

Like a real separate survey, each map uses its own frame: the robot's pose
(x, y, yaw in the SLAM map frame) at the part's first scan becomes the map
frame's origin. Because both parts were recorded within one SLAM session,
the true transform between the two maps is known, and is stored next to the
map (truth.json) to measure the registration error. The registration itself
never reads it.

Mapping: every scan marks its endpoints as hits and the polygon between the
sensor and the endpoints as free. A cell is occupied when it was hit at
least twice and in at least 25% of the scans that covered it.
Output: <name>.pgm and <name>.yaml (map_server format, origin at the
bottom-left corner, row 0 of the image at the top), plus truth.json.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from sensor_msgs.msg import LaserScan

from common import MAP_FRAME, load_tf_buffer, read_bag, stamp_ns

MAX_RANGE = 8.0


def se2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def pose_2d(T):
    return T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--name", required=True, help="Map name (file stem)")
    ap.add_argument("--start", type=float, default=0.0, help="Start, seconds after the first scan")
    ap.add_argument("--end", type=float, default=1e9, help="End, seconds after the first scan")
    ap.add_argument("--resolution", type=float, default=0.05)
    args = ap.parse_args()

    bag = Path(args.bag).expanduser()
    tf = load_tf_buffer(bag)
    scans, t0 = [], None
    for _, msg, _ in read_bag(bag, {"/scan": LaserScan}):
        t = stamp_ns(msg.header)
        t0 = t if t0 is None else t0
        rel = (t - t0) / 1e9
        if args.start <= rel <= args.end:
            T = tf.lookup(MAP_FRAME, msg.header.frame_id, t)
            Tb = tf.lookup(MAP_FRAME, "base_footprint", t)
            if T is not None and Tb is not None:
                scans.append((msg, T, Tb, rel))
    if not scans:
        raise RuntimeError("No scans with TF in the requested time range")

    # The first robot pose of this part defines the map frame.
    S = se2(*pose_2d(scans[0][2]))
    S_inv = np.linalg.inv(S)

    ends, origins = [], []
    for msg, T, _, _ in scans:
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        valid = np.isfinite(r) & (r > msg.range_min) & (r < min(msg.range_max, MAX_RANGE))
        r = np.where(valid, r, 0.0)  # invalid rays carve no free space
        p = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r), np.ones_like(r)])
        pm = (T @ p)[:2]
        o = T[:2, 3]
        pl = (S_inv @ np.vstack([pm, np.ones(pm.shape[1])]))[:2].T
        ol = (S_inv @ np.array([o[0], o[1], 1.0]))[:2]
        ends.append((pl, valid))
        origins.append(ol)

    allp = np.vstack([e[0][e[1]] for e in ends] + [np.array(origins)])
    res = args.resolution
    min_xy = allp.min(0) - 1.0
    max_xy = allp.max(0) + 1.0
    W = int(math.ceil((max_xy[0] - min_xy[0]) / res))
    H = int(math.ceil((max_xy[1] - min_xy[1]) / res))
    to_px = lambda xy: np.stack([(xy[:, 0] - min_xy[0]) / res, H - (xy[:, 1] - min_xy[1]) / res], 1)

    hits = np.zeros((H, W), np.int32)
    seen = np.zeros((H, W), np.int32)
    mask = np.zeros((H, W), np.uint8)
    for (pl, valid), ol in zip(ends, origins):
        poly = to_px(np.vstack([ol[None], pl]))
        mask[:] = 0
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        seen += mask
        px = to_px(pl[valid]).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        np.add.at(hits, (px[ok, 1], px[ok, 0]), 1)

    img = np.full((H, W), 205, np.uint8)
    img[seen >= 2] = 254
    occ = (hits >= 2) & (hits >= 0.25 * np.maximum(seen, hits))
    img[occ] = 0

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{args.name}.pgm"), img)
    meta = {"image": f"{args.name}.pgm", "mode": "trinary", "resolution": res,
            "origin": [round(float(min_xy[0]), 4), round(float(min_xy[1]), 4), 0.0],
            "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25}
    (out / f"{args.name}.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    x, y, yaw = pose_2d(scans[0][2])
    (out / "truth.json").write_text(json.dumps({
        "note": "Pose of this map's frame in the shared SLAM map frame. For validation only.",
        "frame_pose_in_slam_map": {"x": x, "y": y, "yaw_rad": yaw},
        "time_range_s": [scans[0][3], scans[-1][3]], "scans": len(scans)}, indent=2))
    print(f"[DONE] {args.name}: {len(scans)} scans from {scans[0][3]:.0f}-{scans[-1][3]:.0f} s, "
          f"map {W}x{H} px at {res} m, occupied cells {int(occ.sum())} -> {out}")


if __name__ == "__main__":
    main()
