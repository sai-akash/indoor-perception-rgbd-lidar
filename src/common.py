#!/usr/bin/env python3
"""Shared helpers for the Challenge 1 pipeline.

- Reading rosbag2 topics without dynamic imports
- A time-indexed TF buffer with interpolation
- Decoding ROS compressedDepth images
- Converting between world (map frame) metres and occupancy-grid pixels
"""

import bisect
import struct
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

CAMERA_FRAME = "zed_left_camera_optical_frame"
MAP_FRAME = "map"

RGB_TOPIC = "/zed/zed_node/rgb/image_rect_color/compressed"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered/compressedDepth"
CAMINFO_TOPIC = "/zed/zed_node/rgb/camera_info"


# ---------------------------------------------------------------------------
# rosbag2 reading
# ---------------------------------------------------------------------------
def read_bag(bag_dir, topics):
    """Yield (topic, msg, bag_time_ns) for the requested topics only.

    `topics` maps topic name -> message class.
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    while reader.has_next():
        topic, data, t = reader.read_next()
        yield topic, deserialize_message(data, topics[topic]), t


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


# ---------------------------------------------------------------------------
# TF buffer
# ---------------------------------------------------------------------------
def _to_matrix(translation, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = translation
    return T


class TFBuffer:
    """Stores every transform of a bag and answers lookups at any time.

    Dynamic edges are interpolated (linear translation, slerp rotation).
    Static edges are constant.
    """

    def __init__(self, max_extrapolation_ns=100_000_000):
        self.parent = {}      # child -> parent
        self.static = {}      # child -> 4x4
        self.dynamic = {}     # child -> (stamps list, translations list, quats list)
        self.max_extrap = max_extrapolation_ns
        self._finalized = {}

    def add(self, tf_msg, is_static):
        for tr in tf_msg.transforms:
            child, parent = tr.child_frame_id, tr.header.frame_id
            self.parent[child] = parent
            p, q = tr.transform.translation, tr.transform.rotation
            trans = (p.x, p.y, p.z)
            quat = (q.x, q.y, q.z, q.w)
            if is_static:
                self.static[child] = _to_matrix(trans, quat)
            else:
                s, ts, qs = self.dynamic.setdefault(child, ([], [], []))
                s.append(stamp_ns(tr.header))
                ts.append(trans)
                qs.append(quat)

    def finalize(self):
        """Sort dynamic edges by stamp and drop duplicate stamps."""
        for child, (s, ts, qs) in self.dynamic.items():
            s = np.asarray(s, dtype=np.int64)
            order = np.argsort(s, kind="stable")
            s, ts, qs = s[order], np.asarray(ts)[order], np.asarray(qs)[order]
            keep = np.concatenate([[True], np.diff(s) > 0])
            self._finalized[child] = (s[keep], ts[keep], qs[keep])

    def _edge(self, child, t):
        if child in self.static:
            return self.static[child]
        s, ts, qs = self._finalized[child]
        if len(s) == 1:
            return _to_matrix(ts[0], qs[0]) if abs(t - s[0]) <= self.max_extrap else None
        i = bisect.bisect_left(s, t)
        if i == 0:
            return _to_matrix(ts[0], qs[0]) if s[0] - t <= self.max_extrap else None
        if i == len(s):
            return _to_matrix(ts[-1], qs[-1]) if t - s[-1] <= self.max_extrap else None
        t0, t1 = s[i - 1], s[i]
        a = (t - t0) / (t1 - t0)
        trans = (1 - a) * ts[i - 1] + a * ts[i]
        rot = Slerp([0.0, 1.0], Rotation.from_quat([qs[i - 1], qs[i]]))([a])[0]
        T = np.eye(4)
        T[:3, :3] = rot.as_matrix()
        T[:3, 3] = trans
        return T

    def lookup(self, target, source, t):
        """Return the 4x4 transform that maps points in `source` into `target` at time t."""
        T = np.eye(4)
        frame = source
        while frame != target:
            if frame not in self.parent:
                return None
            E = self._edge(frame, t)
            if E is None:
                return None
            T = E @ T
            frame = self.parent[frame]
        return T


def load_tf_buffer(bag_dir, max_extrapolation_ns=100_000_000):
    from tf2_msgs.msg import TFMessage

    buf = TFBuffer(max_extrapolation_ns)
    for topic, msg, _ in read_bag(bag_dir, {"/tf": TFMessage, "/tf_static": TFMessage}):
        buf.add(msg, is_static=(topic == "/tf_static"))
    buf.finalize()
    return buf


# ---------------------------------------------------------------------------
# Depth decoding
# ---------------------------------------------------------------------------
def decode_compressed_depth(msg):
    """Decode a sensor_msgs/CompressedImage from compressed_depth_image_transport.

    Returns depth in metres as float32, with NaN where invalid.

    For "32FC1; compressedDepth" the PNG holds quantized *inverse* depth:
        raw = A / depth + B   ->   depth = A / (raw - B)
    with A and B stored in a 12-byte header (int32 format, float A, float B).
    For "16UC1; compressedDepth" the PNG holds depth in millimetres.
    """
    data = bytes(msg.data)
    _, quant_a, quant_b = struct.unpack("<iff", data[:12])
    raw = cv2.imdecode(np.frombuffer(data[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    raw = raw.astype(np.float32)
    depth = np.full(raw.shape, np.nan, dtype=np.float32)
    valid = raw > 0
    if msg.format.startswith("32FC1"):
        depth[valid] = quant_a / (raw[valid] - quant_b)
    elif msg.format.startswith("16UC1"):
        depth[valid] = raw[valid] / 1000.0
    else:
        raise ValueError(f"Unsupported depth format: {msg.format}")
    return depth


# ---------------------------------------------------------------------------
# Occupancy grid maps
# ---------------------------------------------------------------------------
class GridMap:
    """A ROS map_server map: PGM image plus YAML metadata."""

    def __init__(self, yaml_path):
        yaml_path = Path(yaml_path)
        meta = yaml.safe_load(yaml_path.read_text())
        self.image = cv2.imread(str(yaml_path.parent / meta["image"]), cv2.IMREAD_GRAYSCALE)
        if self.image is None:
            raise FileNotFoundError(yaml_path.parent / meta["image"])
        self.resolution = float(meta["resolution"])
        self.origin = np.asarray(meta["origin"], dtype=float)  # x, y, yaw of the bottom-left pixel
        self.height, self.width = self.image.shape
        c, s = np.cos(self.origin[2]), np.sin(self.origin[2])
        self._rot = np.array([[c, -s], [s, c]])

    def world_to_pixel(self, xy):
        """Map-frame metres -> (col, row) image coordinates, as floats.

        Row 0 is the TOP of the image while the map origin is the BOTTOM-left
        corner, so the row axis is flipped.
        """
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        local = (xy - self.origin[:2]) @ self._rot  # undo origin yaw
        col = local[:, 0] / self.resolution
        row = self.height - local[:, 1] / self.resolution
        return np.stack([col, row], axis=1)

    def occupied_mask(self):
        return self.image < 50

    def unknown_mask(self):
        return (self.image > 180) & (self.image < 230)

    def wall_mask(self, min_pixels=150, dilate_px=2):
        """Occupied cells that belong to large connected structures (walls).

        Small occupied blobs, such as chair legs seen by the laser, are excluded.
        The mask is dilated slightly to cover depth noise around the wall line.
        """
        occ = self.occupied_mask().astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_pixels
        walls = big[labels].astype(np.uint8)
        k = 2 * dilate_px + 1
        return cv2.dilate(walls, np.ones((k, k), np.uint8)).astype(bool)
