#!/usr/bin/env python3
"""Stage 0: extract synchronized RGB + depth + camera pose from a ROS 2 bag.

For every RGB frame that has a depth image with the same timestamp, this saves:
  rgb_XXXXX.jpg        the rectified colour image (original JPEG bytes)
  depth_XXXXX.npz      depth in metres (float16, NaN = invalid)
and records in frames.json the camera pose in the *map* frame at that time.

The pose chain is map -> odom -> base_footprint -> ... -> zed_left_camera_optical_frame,
interpolated at the image timestamp. Including map -> odom matters: it carries
the SLAM drift correction (up to ~18 degrees of yaw in the office survey).
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
from sensor_msgs.msg import CameraInfo, CompressedImage

from common import (CAMERA_FRAME, CAMINFO_TOPIC, DEPTH_TOPIC, MAP_FRAME, RGB_TOPIC,
                    decode_compressed_depth, load_tf_buffer, read_bag, stamp_ns)

SYNC_TOLERANCE_NS = 20_000_000  # RGB and depth must be within 20 ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, help="Bag folder (contains metadata.yaml)")
    ap.add_argument("--out", required=True, help="Output folder for extracted frames")
    ap.add_argument("--stride", type=int, default=2, help="Keep every Nth synchronized frame")
    args = ap.parse_args()

    bag = Path(args.bag).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading TF from {bag}")
    tf = load_tf_buffer(bag)

    pending_depth = OrderedDict()  # stamp -> CompressedImage (undecoded)
    pending_rgb = OrderedDict()
    frames, cam_info = [], None
    n_synced = n_no_tf = 0

    def try_save(rgb_stamp, rgb_msg, depth_msg):
        nonlocal n_synced, n_no_tf
        n_synced += 1
        if (n_synced - 1) % args.stride:
            return
        T = tf.lookup(MAP_FRAME, CAMERA_FRAME, rgb_stamp)
        if T is None:
            n_no_tf += 1
            return
        depth = decode_compressed_depth(depth_msg)
        if depth is None:
            return
        idx = len(frames)
        ext = "png" if "png" in rgb_msg.format.lower() else "jpg"
        rgb_name, depth_name = f"rgb_{idx:05d}.{ext}", f"depth_{idx:05d}.npz"
        (out / rgb_name).write_bytes(bytes(rgb_msg.data))
        np.savez_compressed(out / depth_name, depth=depth.astype(np.float16))
        frames.append({"index": idx, "stamp_ns": int(rgb_stamp), "rgb": rgb_name,
                       "depth": depth_name, "T_map_cam": T.tolist()})
        if idx % 100 == 0:
            print(f"  saved frame {idx} (t={rgb_stamp / 1e9:.2f})")

    def match(stamp, own, other):
        """Find a message in `other` within tolerance of `stamp`."""
        best = min(other, key=lambda s: abs(s - stamp), default=None)
        if best is not None and abs(best - stamp) <= SYNC_TOLERANCE_NS:
            return best
        return None

    topics = {RGB_TOPIC: CompressedImage, DEPTH_TOPIC: CompressedImage, CAMINFO_TOPIC: CameraInfo}
    for topic, msg, _ in read_bag(bag, topics):
        if topic == CAMINFO_TOPIC:
            cam_info = cam_info or msg
            continue
        s = stamp_ns(msg.header)
        if topic == RGB_TOPIC:
            d = match(s, pending_rgb, pending_depth)
            if d is not None:
                try_save(s, msg, pending_depth.pop(d))
            else:
                pending_rgb[s] = msg
        else:
            r = match(s, pending_depth, pending_rgb)
            if r is not None:
                try_save(r, pending_rgb.pop(r), msg)
            else:
                pending_depth[s] = msg
        # Drop stale unmatched messages (older than 1 s)
        for buf in (pending_rgb, pending_depth):
            while buf and next(iter(buf)) < s - 1_000_000_000:
                buf.popitem(last=False)

    if cam_info is None:
        raise RuntimeError("No camera_info found in bag")

    meta = {
        "bag": str(bag),
        "camera_frame": CAMERA_FRAME,
        "map_frame": MAP_FRAME,
        "width": cam_info.width,
        "height": cam_info.height,
        "K": np.asarray(cam_info.k).reshape(3, 3).tolist(),
        "stride": args.stride,
        "frames": frames,
    }
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"[DONE] {n_synced} synchronized RGB-D pairs, saved {len(frames)} "
          f"(stride {args.stride}), {n_no_tf} skipped for missing TF -> {out}")


if __name__ == "__main__":
    main()
