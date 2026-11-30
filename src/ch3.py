#!/usr/bin/env python3
"""Challenge 3: find the rigid transform that aligns two occupancy grid maps.

The two maps come from separate surveys of the same environment, so each has
its own frame and the map origins say nothing about how they relate. The
transform is estimated from the walls in the maps:

  1. Take the occupied cells of both maps as 2D points in metres, each in its
     own map frame.
  2. Global search: for every rotation of map B (1 degree steps), rasterize
     its walls and cross-correlate them (FFT) with a smoothed wall image of
     map A. The correlation peak gives the best translation for that rotation.
     The best rotation is then refined in 0.1 degree steps.
  3. Refine with ICP (iterative closest point): match each B wall point to
     its nearest A wall point, keep the closest 80%, solve the rigid
     transform in closed form (SVD), and repeat with a shrinking distance.
  4. Report the fit: the share of B wall points within 10 cm of an A wall,
     counted only where map A has observed space (the maps overlap partly).
     The best rotation more than 10 degrees away from the winner is reported
     too: a score close to the winner's means the result is ambiguous.

The transform T_A_B maps a point from map B's frame into map A's frame:
    [x_A, y_A, 1]^T = T_A_B @ [x_B, y_B, 1]^T

Outputs in the results folder:
  <name>_transform.json / .yaml   transform, fit quality, map metadata
  <name>_aligned.png              map A (green) and map B (blue) overlaid in A's frame
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from common import GridMap

GRID = 0.05          # search grid (m)
SIGMA = 0.10         # wall match tolerance in the correlation score (m)
INLIER = 0.10        # fit tolerance for the reported score (m)


def wall_points(gm):
    """Occupied cells as (x, y) in the map's own frame (metres)."""
    r, c = np.nonzero(gm.occupied_mask())
    local = np.stack([(c + 0.5) * gm.resolution, (gm.height - r - 0.5) * gm.resolution], 1)
    yaw = gm.origin[2]
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return local @ R.T + gm.origin[:2]


def known_mask_lookup(gm):
    known = ~gm.unknown_mask()

    def is_known(xy):
        px = gm.world_to_pixel(xy).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < gm.width) & (px[:, 1] >= 0) & (px[:, 1] < gm.height)
        out = np.zeros(len(xy), bool)
        out[ok] = known[px[ok, 1], px[ok, 0]]
        return out
    return is_known


def rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def rasterize(pts, origin, shape):
    img = np.zeros(shape, np.float32)
    ij = np.floor((pts - origin) / GRID).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    img[ij[ok, 1], ij[ok, 0]] = 1.0
    return img


def global_search(A, B):
    """Best (theta, t, score) over all rotations, plus the best score > 10 deg away."""
    a0 = A.min(0) - 1.0
    shape_a = tuple((np.ceil((A.max(0) + 1.0 - a0) / GRID)).astype(int)[::-1])
    occ_a = rasterize(A, a0, shape_a)
    dist = distance_transform_edt(occ_a == 0) * GRID
    score_a = np.exp(-dist ** 2 / (2 * SIGMA ** 2)).astype(np.float32)

    def evaluate(theta):
        Bt = B @ rot(theta).T
        b0 = Bt.min(0)
        shape_b = tuple((np.ceil((Bt.max(0) - b0) / GRID) + 1).astype(int)[::-1])
        img_b = rasterize(Bt, b0, shape_b)
        corr = fftconvolve(score_a, img_b[::-1, ::-1], mode="full")
        k = np.unravel_index(np.argmax(corr), corr.shape)
        shift = np.array([k[1] - (shape_b[1] - 1), k[0] - (shape_b[0] - 1)])
        t = a0 + shift * GRID - b0
        return corr[k] / img_b.sum(), t

    coarse = [(math.radians(d),) + evaluate(math.radians(d)) for d in range(0, 360)]
    best = max(coarse, key=lambda r: r[1])
    fine = [(best[0] + math.radians(d),) + evaluate(best[0] + math.radians(d))
            for d in np.arange(-1.0, 1.01, 0.1)]
    best = max(fine, key=lambda r: r[1])
    far = [r for r in coarse if abs((math.degrees(r[0] - best[0]) + 180) % 360 - 180) > 10]
    runner_up = max(far, key=lambda r: r[1])
    return best, runner_up


def icp(A, B, theta, t, iterations=40):
    tree = cKDTree(A)
    R = rot(theta)
    for i in range(iterations):
        max_d = max(0.1, 0.5 * (1 - i / iterations))
        Bt = B @ R.T + t
        d, idx = tree.query(Bt, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        keep = ok & (d <= np.percentile(d[ok], 80))
        P, Q = B[keep], A[idx[keep]]
        mp, mq = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
        Rn = (U @ Vt).T
        if np.linalg.det(Rn) < 0:
            Vt[-1] *= -1
            Rn = (U @ Vt).T
        R, t = Rn, mq - mp @ Rn.T
    return math.atan2(R[1, 0], R[0, 0]), t


def fit_quality(A, B, theta, t, is_known_a):
    Bt = B @ rot(theta).T + t
    in_overlap = is_known_a(Bt)
    d, _ = cKDTree(A).query(Bt[in_overlap])
    return {"overlap_wall_points": int(in_overlap.sum()),
            "inlier_ratio": round(float(np.mean(d < INLIER)), 3) if len(d) else 0.0,
            "rms_inliers_m": round(float(np.sqrt(np.mean(d[d < INLIER] ** 2))), 4) if np.any(d < INLIER) else None}


def render(ga, gb, T, path, title):
    """Draw both maps in A's frame at A's resolution: A green, B blue, shared walls dark."""
    res = ga.resolution
    # B's pixels -> world B -> world A
    rb, cb = np.mgrid[0:gb.height, 0:gb.width]
    xb = gb.origin[0] + (cb + 0.5) * gb.resolution
    yb = gb.origin[1] + (gb.height - rb - 0.5) * gb.resolution
    pa = (T @ np.stack([xb.ravel(), yb.ravel(), np.ones(xb.size)]))[:2].T
    ax0, ay0 = ga.origin[0], ga.origin[1]
    xmin = min(ax0, pa[:, 0].min()) - 0.5
    ymin = min(ay0, pa[:, 1].min()) - 0.5
    xmax = max(ax0 + ga.width * res, pa[:, 0].max()) + 0.5
    ymax = max(ay0 + ga.height * res, pa[:, 1].max()) + 0.5
    W, H = int((xmax - xmin) / res), int((ymax - ymin) / res)
    canvas = np.full((H, W, 3), 230, np.uint8)
    to_px = lambda x, y: (((x - xmin) / res).astype(int), (H - 1 - (y - ymin) / res).astype(int))

    def paint(xs, ys, vals, free_col, occ_col):
        c, r = to_px(xs, ys)
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        c, r, v = c[ok], r[ok], vals[ok]
        f, o = v > 230, v < 50
        canvas[r[f], c[f]] = (canvas[r[f], c[f]] * 0.5 + np.array(free_col) * 0.5).astype(np.uint8)
        canvas[r[o], c[o]] = occ_col

    ra, ca = np.mgrid[0:ga.height, 0:ga.width]
    xa = ga.origin[0] + (ca + 0.5) * res
    ya = ga.origin[1] + (ga.height - ra - 0.5) * res
    paint(xa.ravel(), ya.ravel(), ga.image.ravel(), (200, 255, 200), (0, 140, 0))
    paint(pa[:, 0], pa[:, 1], gb.image.ravel(), (255, 215, 200), (200, 60, 0))
    scale = max(1, int(round(800 / max(H, W))))
    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for k, (txt, col) in enumerate([("map A (survey 1)", (0, 140, 0)), ("map B (survey 2)", (200, 60, 0))]):
        y = 48 + 22 * k
        cv2.rectangle(canvas, (10, y - 12), (26, y + 2), col, -1)
        cv2.putText(canvas, txt, (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Environment name used in output file names")
    ap.add_argument("--map-a", required=True, help="YAML of the reference map (survey 1)")
    ap.add_argument("--map-b", required=True, help="YAML of the map to align (survey 2)")
    ap.add_argument("--out", default="results/challenge3")
    ap.add_argument("--truth-a", help="Optional truth.json of map A, to report the error")
    ap.add_argument("--truth-b", help="Optional truth.json of map B, to report the error")
    args = ap.parse_args()

    ga, gb = GridMap(args.map_a), GridMap(args.map_b)
    A, B = wall_points(ga), wall_points(gb)
    (theta0, s0, t0), (theta_r, s_r, _) = global_search(A, B)
    theta, t = icp(A, B, theta0, t0)
    T = np.array([[math.cos(theta), -math.sin(theta), t[0]],
                  [math.sin(theta), math.cos(theta), t[1]], [0, 0, 1.0]])
    q = fit_quality(A, B, theta, t, known_mask_lookup(ga))
    origin_b_in_a = T @ np.array([gb.origin[0], gb.origin[1], 1.0])

    result = {
        "environment": args.name,
        "convention": "T_A_B maps a point in map B's frame into map A's frame: p_A = T_A_B @ p_B",
        "map_a": {"yaml": str(Path(args.map_a).name), "origin": ga.origin.tolist(), "resolution": ga.resolution},
        "map_b": {"yaml": str(Path(args.map_b).name), "origin": gb.origin.tolist(), "resolution": gb.resolution},
        "T_A_B": [[round(v, 6) for v in row] for row in T.tolist()],
        "translation_m": [round(float(t[0]), 4), round(float(t[1]), 4)],
        "rotation_deg": round(math.degrees(theta), 3),
        "map_b_origin_in_map_a": {"x": round(float(origin_b_in_a[0]), 4), "y": round(float(origin_b_in_a[1]), 4),
                                  "yaw_deg": round(math.degrees(theta + gb.origin[2]), 3)},
        "fit": {**q, "global_score": round(float(s0), 3),
                "best_score_more_than_10deg_away": round(float(s_r), 3),
                "ambiguity_ratio": round(float(s_r / s0), 3)},
    }
    if args.truth_a and args.truth_b:
        pa = json.loads(Path(args.truth_a).read_text())["frame_pose_in_slam_map"]
        pb = json.loads(Path(args.truth_b).read_text())["frame_pose_in_slam_map"]
        se2 = lambda p: np.array([[math.cos(p["yaw_rad"]), -math.sin(p["yaw_rad"]), p["x"]],
                                  [math.sin(p["yaw_rad"]), math.cos(p["yaw_rad"]), p["y"]], [0, 0, 1.0]])
        Tt = np.linalg.inv(se2(pa)) @ se2(pb)
        yaw_t = math.atan2(Tt[1, 0], Tt[0, 0])
        result["validation"] = {
            "true_translation_m": [round(float(Tt[0, 2]), 4), round(float(Tt[1, 2]), 4)],
            "true_rotation_deg": round(math.degrees(yaw_t), 3),
            "translation_error_m": round(float(np.linalg.norm(Tt[:2, 2] - t)), 4),
            "rotation_error_deg": round(abs((math.degrees(theta - yaw_t) + 180) % 360 - 180), 3),
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_transform.json").write_text(json.dumps(result, indent=2))
    (out / f"{args.name}_transform.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    title = (f"{args.name}: rotation {math.degrees(theta):.2f} deg, "
             f"translation ({t[0]:.2f}, {t[1]:.2f}) m, inliers {q['inlier_ratio']:.0%}")
    render(ga, gb, T, out / f"{args.name}_aligned.png", title)
    print(f"[DONE] {args.name}: rotation {math.degrees(theta):.2f} deg, translation ({t[0]:.3f}, {t[1]:.3f}) m, "
          f"fit {q}, ambiguity {result['fit']['ambiguity_ratio']}")
    if "validation" in result:
        v = result["validation"]
        print(f"       truth: rotation {v['true_rotation_deg']} deg, translation {v['true_translation_m']} m -> "
              f"error {v['translation_error_m']} m, {v['rotation_error_deg']} deg")


if __name__ == "__main__":
    main()
