"""Bounded streaming adapter for live ROS 2 RGB-D (realsense-ros topic layout) -> RGBDFrame.

Pure-Python core (LiveRGBDAssembler) is testable without ROS: colour and colour-aligned depth are paired by header
stamp (RGBDPairer), camera_info must match the image size, and the colour optical pose is looked up AT the colour
stamp through a caller-supplied tf_lookup (tf2 Buffer.lookup_transform with the message time). A missing or
extrapolated transform rejects the frame; there is no "latest transform" fallback. Output is a bounded deque (oldest
dropped and counted). Read only: never publishes poses or moves anything in a scene.

make_ros2_node() wires the core to rclpy (imported lazily; needs a ROS 2 Jazzy/Humble Python)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional

import numpy as np

from ..sync import RGBDPairer
from ..types import CameraIntrinsics, DepthModel, FrameRejected, RGBDFrame


@dataclass
class CameraRig:
    robot_id: str
    sensor_id: str
    color_topic: str
    depth_topic: str          # aligned_depth_to_color
    info_topic: str           # colour camera_info
    optical_frame: str        # colour optical frame id expected in headers
    map_frame: str = "map"
    depth_scale_m: float = 0.001
    depth_model: DepthModel = field(default_factory=DepthModel)
    status: str = "configured"
    clock: str = "ros"        # "sim" when the publisher stamps with simulator time (/clock, use_sim_time): needs an epoch


class LiveRGBDAssembler:
    def __init__(self, rig: CameraRig, tf_lookup: Callable[[str, str, float], np.ndarray], slop_s: float = 0.005,
                 max_out: int = 8, pose_sigma_m: float = 0.0):
        self.rig, self.tf_lookup = rig, tf_lookup
        self.pairer = RGBDPairer(slop_s=slop_s)
        self.info: Optional[CameraIntrinsics] = None
        self.out: Deque[RGBDFrame] = deque(maxlen=max_out)
        self.pose_sigma_m = pose_sigma_m
        self.stats = {"frames": 0, "rejected": 0, "dropped_out": 0, "reasons": {}}

    def _reject(self, why: str):
        self.stats["rejected"] += 1
        self.stats["reasons"][why.split(":")[0]] = self.stats["reasons"].get(why.split(":")[0], 0) + 1

    def on_info(self, K: CameraIntrinsics):
        self.info = K

    def on_color(self, stamp_s: float, frame_id: str, rgb: np.ndarray):
        if frame_id and frame_id != self.rig.optical_frame:
            self._reject(f"frame_id: {frame_id} != {self.rig.optical_frame}"); return
        for pair in self.pairer.push_color(stamp_s, rgb):
            self._emit(*pair)

    def on_depth(self, stamp_s: float, frame_id: str, depth_raw: np.ndarray):
        if frame_id and frame_id != self.rig.optical_frame:
            self._reject(f"depth frame_id: {frame_id} != {self.rig.optical_frame} (not colour-aligned)"); return
        for pair in self.pairer.push_depth(stamp_s, depth_raw):
            self._emit(*pair)

    def _emit(self, tc, rgb, td, depth_raw):
        if self.info is None:
            self._reject("no camera_info"); return
        if rgb.shape[:2] != (self.info.height, self.info.width) or depth_raw.shape[:2] != rgb.shape[:2]:
            self._reject(f"size: rgb {rgb.shape[:2]} depth {depth_raw.shape[:2]} info {(self.info.height, self.info.width)}"); return
        try:
            T = np.asarray(self.tf_lookup(self.rig.map_frame, self.rig.optical_frame, tc), float)
        except Exception as e:
            self._reject(f"tf: {e}"); return
        depth = depth_raw.astype(np.float32) * (self.rig.depth_scale_m if depth_raw.dtype != np.float32 else 1.0)
        f = RGBDFrame(self.rig.robot_id, self.rig.sensor_id, tc, self.rig.clock, rgb, depth, self.info, T, tc, self.rig.map_frame,
                      self.rig.optical_frame, td, self.rig.depth_model, self.pose_sigma_m,
                      {"kind": "ros2-live", "color_topic": self.rig.color_topic, "depth_topic": self.rig.depth_topic,
                       "pose_source": "tf2 lookup at colour header stamp"})
        if len(self.out) == self.out.maxlen:
            self.stats["dropped_out"] += 1
        self.out.append(f); self.stats["frames"] += 1

    def pop(self) -> Optional[RGBDFrame]:
        return self.out.popleft() if self.out else None


def decode_image(msg) -> np.ndarray:
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), dtype={"rgb8": np.uint8, "bgr8": np.uint8, "16uc1": np.uint16, "mono16": np.uint16,
                                                  "32fc1": np.float32}[enc])
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(msg.height, msg.step // 1)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if enc == "bgr8" else img.copy()
    row = msg.step // buf.itemsize
    return buf.reshape(msg.height, row)[:, :msg.width].copy()


def decode_compressed_color(fmt: str, data: bytes) -> np.ndarray:
    """sensor_msgs/CompressedImage colour (image_transport 'compressed': e.g. 'rgb8; jpeg compressed bgr8') -> RGB."""
    import cv2
    img = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"undecodable compressed colour ({fmt})")
    return img[..., ::-1].copy()      # OpenCV decodes to BGR


def decode_compressed_depth(fmt: str, data: bytes) -> np.ndarray:
    """compressed_depth_image_transport: 12-byte ConfigHeader + PNG of 16UC1 (mm). Lossless; RVL/32FC1 refused."""
    import cv2
    f = (fmt or "").lower()
    if "16uc1" not in f or "png" not in f:
        raise ValueError(f"unsupported compressedDepth format {fmt!r} (need '16UC1; compressedDepth png')")
    buf = bytes(data)
    i = buf.find(b"\x89PNG")
    if i < 0:
        raise ValueError("compressedDepth payload has no PNG signature")
    d = cv2.imdecode(np.frombuffer(buf[i:], np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None or d.dtype != np.uint16:
        raise ValueError("compressedDepth PNG did not decode to uint16")
    return d


def make_ros2_node(rigs: List[CameraRig], on_frame: Callable[[RGBDFrame], None], node_name: str = "crossbot_perception_rgbd",
                   tf_timeout_s: float = 0.05, max_out: int = 8):
    """Create an rclpy node subscribing every rig. Returns (node, assemblers). Caller spins the node.
    Topics ending in /compressed (colour) or /compressedDepth (depth) are subscribed as sensor_msgs/CompressedImage."""
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    import tf2_ros

    node = Node(node_name)
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
    tf2_ros.TransformListener(buf, node)

    def lookup(parent, child, stamp_s):
        sec = int(stamp_s); nsec = int(round((stamp_s - sec) * 1e9))
        t = buf.lookup_transform(parent, child, Time(seconds=sec, nanoseconds=nsec), timeout=Duration(seconds=tf_timeout_s))
        q = t.transform.rotation; p = t.transform.translation
        from ..sync import _R_from_quat
        T = np.eye(4); T[:3, :3] = _R_from_quat([q.w, q.x, q.y, q.z]); T[:3, 3] = [p.x, p.y, p.z]
        return T

    asm: Dict[str, LiveRGBDAssembler] = {}
    for rig in rigs:
        a = LiveRGBDAssembler(rig, lookup, max_out=max_out); asm[rig.sensor_id] = a

        def st(h):
            return h.stamp.sec + h.stamp.nanosec * 1e-9

        def mk(a=a):
            def on_c(m):
                try:
                    img = decode_compressed_color(m.format, m.data) if hasattr(m, "format") else decode_image(m)
                except Exception as e:
                    a._reject(f"decode colour: {e}"); return
                a.on_color(st(m.header), m.header.frame_id, img); _drain(a)

            def on_d(m):
                try:
                    img = decode_compressed_depth(m.format, m.data) if hasattr(m, "format") else decode_image(m)
                except Exception as e:
                    a._reject(f"decode depth: {e}"); return
                a.on_depth(st(m.header), m.header.frame_id, img); _drain(a)

            def on_i(m):
                a.on_info(CameraIntrinsics(m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height))
            return on_c, on_d, on_i

        def _drain(a):
            f = a.pop()
            while f is not None:
                on_frame(f); f = a.pop()

        c, d, i = mk()
        node.create_subscription(CompressedImage if rig.color_topic.endswith("/compressed") else Image, rig.color_topic, c, qos_profile_sensor_data)
        node.create_subscription(CompressedImage if rig.depth_topic.endswith("/compressedDepth") else Image, rig.depth_topic, d, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, rig.info_topic, i, qos_profile_sensor_data)
    return node, asm


def rigs_from_config(cfg: dict) -> List[CameraRig]:
    out = []
    for r in cfg.get("rigs", []):
        dm = DepthModel(**r.get("depth_model", {})) if r.get("depth_model") else DepthModel()
        out.append(CameraRig(r["robot_id"], r["sensor_id"], r["color_topic"], r["depth_topic"], r["info_topic"],
                             r["optical_frame"], r.get("map_frame", "map"), r.get("depth_scale_m", 0.001), dm, r.get("status", "configured"),
                             r.get("clock", "ros")))
    return out
