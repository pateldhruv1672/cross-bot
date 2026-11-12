"""Typed records for perception. Observations are immutable (frozen dataclasses, tuples) and carry robot, sensor,
time, frame and provenance. Nothing here is ground truth: simulator truth is only read by tools/perception/eval_*.py."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np

OBSERVATION_SCHEMA = "crossbot-perception/observation-v1"


class FrameRejected(ValueError):
    """A frame (or frame + transform pair) failed a consistency check and must not produce observations."""


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @classmethod
    def from_dict(cls, d: Dict[str, Any], width: int, height: int) -> "CameraIntrinsics":
        return cls(float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]), int(width), int(height))


@dataclass(frozen=True)
class DepthModel:
    """Depth validity and noise. Defaults: Intel RealSense D435i at 848x480 (d435i_profile.json):
    min-Z 0.195 m, 50 mm baseline, ~0.08 px disparity RMS. sigma_z(z) = z^2 * sigma_px / (f_depth * B)."""
    min_m: float = 0.195
    max_m: float = 6.0
    baseline_m: float = 0.05
    disparity_sigma_px: float = 0.08
    depth_fx_px: float = 446.8
    name: str = "d435i_848x480"

    def sigma_z(self, z: np.ndarray) -> np.ndarray:
        return np.square(z) * self.disparity_sigma_px / (self.depth_fx_px * self.baseline_m)


@dataclass
class RGBDFrame:
    """One registered RGB-D capture. depth_m is aligned to the colour image (0 or NaN = invalid). T_map_optical is the
    colour optical frame (+Z forward, +Y down) in map_frame AT CAPTURE TIME (pose_stamp_s must match stamp_s)."""
    robot_id: str
    sensor_id: str
    stamp_s: float
    clock: str                       # "sim" | "ros" | "wall"
    rgb: np.ndarray                  # (H, W, 3) uint8
    depth_m: Optional[np.ndarray]    # (H, W) float32, aligned to colour; None for RGB-only cameras
    intrinsics: CameraIntrinsics
    T_map_optical: np.ndarray        # (4, 4)
    pose_stamp_s: float
    map_frame: str = "world"
    optical_frame: str = ""
    depth_stamp_s: Optional[float] = None
    depth_model: DepthModel = field(default_factory=DepthModel)
    pose_sigma_m: float = 0.0        # extra 1-sigma pose uncertainty (calibration / capture-time lag), metres
    source: Dict[str, Any] = field(default_factory=dict)   # episode, index, files (provenance; never truth)

    @property
    def key(self) -> str:
        return f"{self.robot_id}/{self.sensor_id}@{self.stamp_s:.4f}"


@dataclass(frozen=True)
class Detection2D:
    concept: str
    score: float
    box_xyxy: Tuple[float, float, float, float]
    mask: np.ndarray = field(compare=False, repr=False)   # (H, W) bool
    track_namespace: Optional[str] = None   # e.g. "sam3video:<session>:<sensor>"; per-video, NOT a global identity
    local_track_id: Optional[int] = None
    segmenter: str = ""


def _round(x, nd=5):
    return None if x is None else np.round(np.asarray(x, float), nd).tolist()


@dataclass(frozen=True)
class ObjectObservation:
    """One measured object observation (visible-surface geometry). Immutable; obs_id is a content hash."""
    obs_id: str
    robot_id: str
    sensor_id: str
    stamp_s: float
    clock: str
    map_frame: str
    optical_frame: str
    concept: str
    score: float
    box_xyxy: Tuple[float, ...]
    track_namespace: Optional[str]
    local_track_id: Optional[int]
    centroid_m: Optional[Tuple[float, float, float]]       # robust visible-surface centroid in map_frame, metres
    covariance_m2: Optional[Tuple[Tuple[float, ...], ...]]  # 3x3, map_frame
    extent_m: Optional[Tuple[float, float, float]]          # axis-aligned (map) 2-98 percentile extent, metres
    extent_lower_bound: bool                                # True when the mask is cut by the image border / sparse depth
    n_mask_px: int
    n_depth_points: int
    n_inliers: int
    valid_depth_fraction: float
    depth_median_m: Optional[float]
    quality: Tuple[str, ...]
    measured: bool                                          # False: no metric geometry (RGB-only / no valid depth)
    refs: Tuple[Tuple[str, str], ...] = ()                  # (kind, path): mask, image, depth, cloud, overlay
    provenance: Tuple[Tuple[str, Any], ...] = ()
    measurement_sigma_m: Optional[Tuple[float, float, float]] = None   # sqrt(diag) WITHOUT the view-dependence term
    schema: str = OBSERVATION_SCHEMA

    def to_record(self) -> Dict[str, Any]:
        d = asdict(self)
        d["refs"] = dict(self.refs)
        d["provenance"] = dict(self.provenance)
        d["units"] = {"centroid_m": "m", "covariance_m2": "m^2", "extent_m": "m", "stamp_s": "s (" + self.clock + ")"}
        return d

    @staticmethod
    def make_id(robot_id, sensor_id, stamp_s, concept, track_ns, local_id, box) -> str:
        h = hashlib.sha1(json.dumps([robot_id, sensor_id, round(float(stamp_s), 6), concept, track_ns, local_id,
                                     [round(float(b), 1) for b in box]]).encode()).hexdigest()[:16]
        return "obs_" + h


def freeze_cov(c):
    return None if c is None else tuple(tuple(float(v) for v in row) for row in np.asarray(c, float))
