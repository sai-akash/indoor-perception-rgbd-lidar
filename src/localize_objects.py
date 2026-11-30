#!/usr/bin/env python3
"""Stage 2: turn 2D detections into oriented 3D objects in the map frame.

For each 2D detection:
  1. Sample the depth pixels inside the box and back-project them with the
     pinhole model, then move them into the map frame with the camera pose.
  2. Remove floor and ceiling points by height, and remove the background
     seen through or behind the object: only points within a class-specific
     depth range behind the object's front surface are kept. If a map is
     given, points in unexplored map cells (views through windows and
     doorways) and points on the map's walls are dropped too.
  3. Store the remaining points as one observation.

Across frames:
  4. Observations of the same class are grouped greedily around running
     centres. Greedy assignment with a small radius avoids the chaining
     effect of single-linkage clustering, where a row of chairs merges into one.
     Groups with fewer than --min-obs distinct frames are dropped as noise.
  5. Each group's points, seen from many viewpoints, are projected onto the
     floor. Only floor cells that a share of the group's observations agree
     on are kept, since background points change with the viewpoint while the
     object stays put. An oriented rectangle is fitted with cv2.minAreaRect.
  6. Overlapping boxes are resolved: strong same-class overlaps are merged.
     Otherwise the smaller box is shrunk first, then the other (a chair pushed
     under a table gives way to the table). If neither separates them, the
     weaker object is dropped. Boxes left thinner than MIN_SIDE are dropped.
     Tables surrounded by chairs usually lose this contest, because chairs
     pushed under a table overlap it heavily and have more sightings.
     --allow-under-table keeps both by permitting Chair/Table overlaps only.

Objects from other sources, such as bathtubs from bathtub_rule.py, can be
added with --extra-objects. They are fixed: they take part in the overlap
check first, and a same-class detection that overlaps one is dropped.

Every object records its "source": the detector of most of its sightings,
or the rule that produced it, and "lookalike_share": the share of its
sightings that the open-vocabulary model called a known lookalike such as
"tripod". --veto-share drops objects at or above that share (off by default,
because on the office survey it removed real white chairs).

Writes objects.json in the output folder.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from common import GridMap

# extent: how far behind the front surface an object can reach (m)
# radius: grouping radius between observation centres (m)
# max_size: largest plausible footprint side (m)
CLASS_PARAMS = {
    "Chair": {"extent": 0.6, "radius": 0.45, "max_size": 1.0},
    "WC":    {"extent": 0.7, "radius": 0.5,  "max_size": 0.9},
    "Table": {"extent": 1.5, "radius": 0.9,  "max_size": 3.0},
    "Couch": {"extent": 1.0, "radius": 1.2,  "max_size": 2.5},
    "Bathtub": {"extent": 0.9, "radius": 1.0, "max_size": 2.2},
    "Shelf": {"extent": 0.5, "radius": 0.6,  "max_size": 2.5},
}

MIN_RANGE, MAX_RANGE = 0.3, 3.5        # trusted depth range (m); ZED error grows with range squared
MIN_Z, MAX_Z = 0.08, 2.0               # height band above the floor (m)
SUPPORT_SHARE = 0.15                   # share of observations that must agree on a footprint cell
MIN_AREA = 0.03                        # smallest plausible footprint (m^2)
MIN_SIDE = 0.15                        # thinner boxes are fragments, not objects (m)
PIXEL_STEP = 3                         # depth sampling step inside a box
BORDER_PX = 5                          # boxes touching the image side are partial views
CELL = 0.03                            # footprint grid cell (m)


# ---------------------------------------------------------------------------
# Per-detection observation
# ---------------------------------------------------------------------------
def observe(det, depth, K, T_map_cam, width, grid=None):
    x1, y1, x2, y2 = det["bbox"]
    if x1 < BORDER_PX or x2 > width - BORDER_PX:
        return None
    params = CLASS_PARAMS[det["class"]]
    h, w = depth.shape
    u0, u1 = int(max(0, x1)), int(min(w, x2))
    v0, v1 = int(max(0, y1)), int(min(h, y2))
    vv, uu = np.mgrid[v0:v1:PIXEL_STEP, u0:u1:PIXEL_STEP]
    d = depth[vv, uu].astype(np.float64)
    ok = np.isfinite(d) & (d > MIN_RANGE) & (d < MAX_RANGE)
    if ok.sum() < 30:
        return None
    d, uu, vv = d[ok], uu[ok], vv[ok]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pc = np.stack([(uu - cx) * d / fx, (vv - cy) * d / fy, d, np.ones_like(d)])
    pm = (T_map_cam @ pc)[:3].T

    keep = (pm[:, 2] > MIN_Z) & (pm[:, 2] < MAX_Z)
    if keep.sum() < 30:
        return None
    pm, d = pm[keep], d[keep]
    if grid is not None:
        px = grid.world_to_pixel(pm[:, :2]).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < grid.width) & (px[:, 1] >= 0) & (px[:, 1] < grid.height)
        keep = np.zeros(len(pm), bool)
        r, c = px[inside, 1], px[inside, 0]
        keep[inside] = ~grid.unknown_mask()[r, c] & ~grid.walls[r, c]
        pm, d = pm[keep], d[keep]
        if len(pm) < 30:
            return None
    front = np.percentile(d, 10)
    keep = d <= front + params["extent"]
    pm = pm[keep]
    if len(pm) < 30:
        return None
    if len(pm) > 600:
        pm = pm[np.random.default_rng(0).choice(len(pm), 600, replace=False)]
    return {"class": det["class"], "confidence": det["confidence"], "source": det.get("source", "unknown"),
            "lookalike": (det.get("lookalike") or [None])[0],
            "center": np.median(pm[:, :2], axis=0), "points": pm, "range": float(front)}


# ---------------------------------------------------------------------------
# Grouping observations into objects
# ---------------------------------------------------------------------------
def group(observations, radius, iterations=3):
    """Greedy grouping by confidence, then a few k-means style reassignments."""
    obs = sorted(observations, key=lambda o: o["confidence"], reverse=True)
    centres = []
    for o in obs:
        if centres:
            dist = np.linalg.norm(np.asarray(centres) - o["center"], axis=1)
            if dist.min() < radius:
                continue
        centres.append(o["center"])
    centres = np.asarray(centres)
    for _ in range(iterations):
        members = [[] for _ in centres]
        for o in obs:
            dist = np.linalg.norm(centres - o["center"], axis=1)
            i = int(dist.argmin())
            if dist[i] < radius:
                members[i].append(o)
        centres = np.asarray([np.median([o["center"] for o in m], axis=0) if m else c
                              for m, c in zip(members, centres)])
    return [m for m in members if m]


def fit_box(members, cls):
    """Fit an oriented footprint rectangle to the points of all member observations."""
    max_size = CLASS_PARAMS[cls]["max_size"]
    centre = np.median([o["center"] for o in members], axis=0)

    # Count how many observations hit each floor cell; keep cells seen at least twice.
    support = {}
    for k, o in enumerate(members):
        cells = {tuple(c) for c in np.floor(o["points"][:, :2] / CELL).astype(int)}
        for c in cells:
            support.setdefault(c, set()).add(k)
    need = max(2, int(math.ceil(SUPPORT_SHARE * len(members))))
    cells = np.asarray([c for c, s in support.items() if len(s) >= need], dtype=float)
    if len(cells) < 4:
        return None
    xy = (cells + 0.5) * CELL
    xy = xy[np.linalg.norm(xy - centre, axis=1) < max_size * 0.75]
    if len(xy) < 4:
        return None

    (cx, cy), (w, l), angle = cv2.minAreaRect((xy * 1000).astype(np.float32))
    cx, cy, w, l = cx / 1000, cy / 1000, max(w / 1000, CELL * 2), max(l / 1000, CELL * 2)
    w, l = min(w, max_size), min(l, max_size)
    if w * l < MIN_AREA or min(w, l) < MIN_SIDE:
        return None
    yaw = math.radians(angle)
    if w < l:  # report length along the yaw direction
        w, l, yaw = l, w, yaw + math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2

    z = np.concatenate([o["points"][:, 2] for o in members])
    height = float(np.percentile(z, 95))
    confs = sorted((o["confidence"] for o in members), reverse=True)
    sources = [o["source"] for o in members]
    return {
        "class": cls,
        "source": max(set(sources), key=sources.count),
        "lookalike_share": round(float(np.mean([o["lookalike"] is not None for o in members])), 3),
        "confidence": round(float(np.mean(confs[:5])), 3),
        "num_observations": len(members),
        "score": float(sum(confs)),
        "pose": {"position": [round(cx, 3), round(cy, 3), round(height / 2, 3)],
                 "yaw": round(yaw, 4),
                 "orientation": [0.0, 0.0, round(math.sin(yaw / 2), 4), round(math.cos(yaw / 2), 4)]},
        "dimensions": {"length": round(w, 3), "width": round(l, 3), "height": round(height, 3)},
        "_members": members,
    }


def corners(obj, scale=1.0):
    cx, cy = obj["pose"]["position"][:2]
    L, W = obj["dimensions"]["length"] * scale, obj["dimensions"]["width"] * scale
    yaw = obj["pose"]["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[L, W], [-L, W], [-L, -W], [L, -W]]) / 2
    return local @ np.array([[c, s], [-s, c]]) + [cx, cy]


def overlap_area(a, b, scale_a=1.0):
    pa = corners(a, scale_a).astype(np.float32)
    pb = corners(b).astype(np.float32)
    area, _ = cv2.intersectConvexConvex(pa, pb)
    return area


def shrink_to_clear(obj, other):
    """Shrink `obj` about its centre until it no longer overlaps `other`."""
    for scale in (0.9, 0.8, 0.7, 0.6):
        if overlap_area(obj, other, scale) <= 1e-4:
            obj["dimensions"]["length"] = round(obj["dimensions"]["length"] * scale, 3)
            obj["dimensions"]["width"] = round(obj["dimensions"]["width"] * scale, 3)
            return True
    return False


def resolve_overlaps(objects, allow_under_table=False):
    """Ensure no two footprints overlap. Shrinking a box never creates a new overlap."""
    def exempt(a, b):
        return allow_under_table and {a["class"], b["class"]} == {"Chair", "Table"}

    kept = []
    for obj in sorted(objects, key=lambda o: o["score"], reverse=True):
        while True:
            clash = next(((k, a) for k in kept
                          if not exempt(obj, k) and (a := overlap_area(obj, k)) > 1e-4), None)
            if clash is None:
                kept.append(obj)
                break
            k, inter = clash
            area = obj["dimensions"]["length"] * obj["dimensions"]["width"]
            k_area = k["dimensions"]["length"] * k["dimensions"]["width"]
            if k["class"] == obj["class"] and inter / min(area, k_area) > 0.3:
                if "_members" not in k or "_members" not in obj:
                    break  # a fixed object (e.g. from the bathtub rule) wins: drop the detection
                merged = fit_box(k["_members"] + obj["_members"], k["class"])
                if merged is not None:
                    kept.remove(k)
                    obj = merged  # re-check the merged box against the rest
                    continue
            small, big = (obj, k) if area <= k_area else (k, obj)
            if shrink_to_clear(small, big) or shrink_to_clear(big, small):
                continue  # re-check against the remaining boxes
            break  # cannot separate them: drop the weaker object
    return [o for o in kept if min(o["dimensions"]["length"], o["dimensions"]["width"]) >= MIN_SIDE]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="Folder produced by read_rosbag.py")
    ap.add_argument("--detections", required=True, help="detections.json from det_sample.py")
    ap.add_argument("--out", required=True, help="Output folder for objects.json")
    ap.add_argument("--min-obs", type=int, default=5, help="Minimum frames an object must be seen in")
    ap.add_argument("--map", help="Optional map YAML; points in unexplored cells and on walls are dropped")
    ap.add_argument("--allow-under-table", action="store_true",
                    help="Allow chairs to overlap tables (chairs pushed under a table)")
    ap.add_argument("--veto-share", type=float, default=None,
                    help="Drop objects whose share of lookalike sightings is at least this (off by default)")
    ap.add_argument("--extra-objects", nargs="*", default=[],
                    help="objects.json-style files whose objects are added as fixed objects")
    args = ap.parse_args()

    frames_dir = Path(args.frames).expanduser()
    meta = json.loads((frames_dir / "frames.json").read_text())
    K = np.asarray(meta["K"])
    dets = json.loads(Path(args.detections).expanduser().read_text())
    grid = GridMap(Path(args.map).expanduser()) if args.map else None
    if grid is not None:
        grid.walls = grid.wall_mask()

    observations = []
    for i, f in enumerate(meta["frames"]):
        frame_dets = dets.get(f["rgb"], [])
        if not frame_dets:
            continue
        depth = np.load(frames_dir / f["depth"])["depth"]
        T = np.asarray(f["T_map_cam"])
        for det in frame_dets:
            o = observe(det, depth, K, T, meta["width"], grid)
            if o is not None:
                o["frame"] = f["index"]
                observations.append(o)
        if i % 200 == 0:
            print(f"  frame {i}/{len(meta['frames'])}: {len(observations)} observations")
    print(f"[INFO] {len(observations)} usable 3D observations")

    objects = []
    for cls, params in CLASS_PARAMS.items():
        cls_obs = [o for o in observations if o["class"] == cls]
        if not cls_obs:
            continue
        groups = group(cls_obs, params["radius"])
        groups = [g for g in groups if len({o["frame"] for o in g}) >= args.min_obs]
        fitted = [b for b in (fit_box(g, cls) for g in groups) if b is not None]
        if args.veto_share is not None:
            vetoed = [b for b in fitted if b["lookalike_share"] >= args.veto_share]
            fitted = [b for b in fitted if b["lookalike_share"] < args.veto_share]
            if vetoed:
                print(f"[INFO] {cls}: dropped {len(vetoed)} object(s) as lookalikes")
        print(f"[INFO] {cls}: {len(cls_obs)} observations -> {len(fitted)} objects")
        objects += fitted

    for path in args.extra_objects:
        extra = json.loads(Path(path).expanduser().read_text())["objects"]
        for o in extra:
            o["score"] = 1e9  # fixed objects are placed first
        print(f"[INFO] {len(extra)} fixed object(s) from {path}")
        objects += extra

    objects = resolve_overlaps(objects, args.allow_under_table)
    for i, o in enumerate(sorted(objects, key=lambda o: (o["class"], -o["score"]))):
        o["id"] = i
        o["footprint_corners"] = [[round(x, 3), round(y, 3)] for x, y in corners(o)]
        o.pop("_members", None)
        o.pop("score", None)
    objects.sort(key=lambda o: o["id"])

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "objects.json").write_text(json.dumps(
        {"frame": meta["map_frame"], "objects": objects}, indent=2))
    counts = {}
    for o in objects:
        counts[o["class"]] = counts.get(o["class"], 0) + 1
    print(f"[DONE] {len(objects)} objects {counts} -> {out / 'objects.json'}")


if __name__ == "__main__":
    main()
