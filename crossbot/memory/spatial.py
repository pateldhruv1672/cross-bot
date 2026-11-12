"""Spatial model for Cross-Bot memory (pure Python; the Neo4j store persists what this computes).

Frame: every stored position is in the `map` frame (coffee lab: origin at the SW interior floor corner, +x east, +y north,
z up, metres). An observation in another frame must come with an explicit Transform(parent='map', child=<frame>);
otherwise FrameError. Nothing is ever assumed to be in the map frame.

Object pose estimate: static-object Kalman fusion of position observations (inverse-variance weighting with full 3x3
covariance). An observation whose innovation fails a chi-square gate (99.9 %, 3 dof) AND moves more than `min_move_m`
is a relocation: the old estimate becomes a closed history segment and the estimate restarts from the new observation.

Negative evidence (OCC4M-style object persistence): a ViewObservation says which space a sensor actually saw. An object
whose current estimate lies inside that view, that was neither detected nor reported occluded, loses confidence and is
marked possibly_moved; below `missing_conf` it is marked missing. Occlusion reasoning (depth test) is the perception
side's job: it reports occluded entity ids.

Regions: places have a 2D polygon footprint (+ optional z range); located_in is the smallest-area region containing
the fused position.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

MAP_FRAME = "map"
CHI2_3_999 = 16.266           # chi-square 99.9 % quantile, 3 dof
DEFAULT_STD_M = 0.05          # used only if an observation carries neither covariance nor position_std -> rejected instead


class FrameError(ValueError):
    """Pose not in the map frame and no matching transform given."""


class ObservationError(ValueError):
    """Malformed observation (units, ranges, missing uncertainty)."""


# ---------------- rotations ----------------
def quat_to_R(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        raise ObservationError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R: np.ndarray) -> List[float]:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


@dataclass
class Transform:
    """Rigid transform child -> parent: p_parent = R p_child + t. `matrix` is 4x4 row-major."""
    parent: str
    child: str
    matrix: List[List[float]]
    stamp: Optional[float] = None

    @classmethod
    def from_pose(cls, parent: str, child: str, translation: Sequence[float], quat: Sequence[float], stamp: Optional[float] = None):
        M = np.eye(4); M[:3, :3] = quat_to_R(quat); M[:3, 3] = np.asarray(translation, float)
        return cls(parent, child, M.tolist(), stamp)

    @property
    def M(self) -> np.ndarray:
        M = np.asarray(self.matrix, float)
        if M.shape != (4, 4) or not np.allclose(M[3], [0, 0, 0, 1]):
            raise FrameError("transform matrix must be 4x4 homogeneous")
        R = M[:3, :3]
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-5) or abs(np.linalg.det(R) - 1) > 1e-4:
            raise FrameError("transform rotation is not orthonormal")
        return M


def _cov3(cov: Optional[Sequence[float]], std: Optional[float]) -> np.ndarray:
    if cov is not None:
        c = np.asarray(cov, float).reshape(-1)
        if c.size == 36:
            C = c.reshape(6, 6)[:3, :3]
        elif c.size == 9:
            C = c.reshape(3, 3)
        else:
            raise ObservationError("covariance must have 9 (3x3) or 36 (6x6) entries")
        C = 0.5 * (C + C.T)
        if np.any(np.linalg.eigvalsh(C) <= 0):
            raise ObservationError("covariance must be positive definite")
        return C
    if std is not None:
        if not (0 < float(std) < 10):
            raise ObservationError("position_std must be in metres, 0 < std < 10")
        return np.eye(3) * float(std) ** 2
    raise ObservationError("observation needs covariance or position_std (uncertainty is mandatory)")


# ---------------- observations (perception -> memory contract v1; see Firebase pilot/interfaces/perceptionMemory) ----------------
@dataclass
class ObjectObservation:
    robot: str
    sensor: str
    stamp: float
    frame_id: str
    position: List[float]
    label: str
    score: float = 1.0
    covariance: Optional[List[float]] = None
    position_std: Optional[float] = None
    orientation: Optional[List[float]] = None
    extent: Optional[List[float]] = None
    track_id: Optional[str] = None
    entity_id: Optional[str] = None
    identity_confidence: float = 0.0
    evidence: List[str] = field(default_factory=list)
    model: str = ""
    source: str = "perception"

    def validate(self):
        if self.source != "perception":
            raise ObservationError("ObjectObservation.source must be 'perception' (authored layout uses add_place/add_layout_object)")
        if not self.robot or not self.sensor or not self.frame_id:
            raise ObservationError("robot, sensor and frame_id are required")
        if not (self.stamp and math.isfinite(self.stamp) and self.stamp > 1e8):
            raise ObservationError("stamp must be unix seconds")
        p = np.asarray(self.position, float)
        if p.shape != (3,) or not np.all(np.isfinite(p)) or np.any(np.abs(p) > 1e4):
            raise ObservationError("position must be 3 finite metres")
        if not (0.0 <= float(self.score) <= 1.0) or not (0.0 <= float(self.identity_confidence) <= 1.0):
            raise ObservationError("score and identity_confidence must be in [0, 1]")
        if self.extent is not None and (len(self.extent) != 3 or min(self.extent) < 0 or max(self.extent) > 20):
            raise ObservationError("extent must be 3 non-negative metres")
        _cov3(self.covariance, self.position_std)


@dataclass
class ViewObservation:
    robot: str
    sensor: str
    stamp: float
    frame_id: str
    camera_position: List[float]
    camera_orientation: List[float]        # optical frame: +z forward, +x right, +y down
    hfov_deg: float
    vfov_deg: float
    max_range_m: float
    min_range_m: float = 0.1
    seen_entity_ids: List[str] = field(default_factory=list)
    occluded_entity_ids: List[str] = field(default_factory=list)


def to_map(frame_id: str, position, cov3: np.ndarray, orientation=None, transform: Optional[Transform] = None):
    """Return (position, covariance, orientation) in the map frame. Raises FrameError rather than guessing."""
    p = np.asarray(position, float)
    if frame_id == MAP_FRAME:
        if transform is not None and transform.child != MAP_FRAME:
            raise FrameError(f"observation is in map but a transform for '{transform.child}' was given")
        return p, cov3, (list(orientation) if orientation is not None else None)
    if transform is None:
        raise FrameError(f"pose in frame '{frame_id}' and no transform to '{MAP_FRAME}' given")
    if transform.parent != MAP_FRAME or transform.child != frame_id:
        raise FrameError(f"transform is {transform.child}->{transform.parent}, need {frame_id}->{MAP_FRAME}")
    M = transform.M; R = M[:3, :3]
    q = R_to_quat(R @ quat_to_R(orientation)) if orientation is not None else None
    return R @ p + M[:3, 3], R @ cov3 @ R.T, q


@dataclass
class PoseEstimate:
    position: List[float]
    cov: List[float]                      # 3x3 row-major, m^2
    last_seen: float
    first_seen: float
    n_obs: int = 1
    extent: Optional[List[float]] = None
    orientation: Optional[List[float]] = None
    confidence: float = 1.0               # belief that the object is still at `position`
    status: str = "confirmed"             # confirmed | possibly_moved | missing
    observers: List[str] = field(default_factory=list)
    misses: int = 0

    @property
    def P(self) -> np.ndarray:
        return np.asarray(self.cov, float).reshape(3, 3)

    @property
    def std(self) -> float:
        return float(math.sqrt(max(np.trace(self.P) / 3.0, 0.0)))


def fuse(est: Optional[PoseEstimate], z: np.ndarray, R: np.ndarray, t: float, robot: str, extent=None, orientation=None,
         min_move_m: float = 0.15, gate: float = CHI2_3_999) -> Tuple[PoseEstimate, Optional[PoseEstimate], float]:
    """Static-object Kalman update. Returns (new estimate, closed segment if relocated else None, mahalanobis^2)."""
    if est is None:
        return PoseEstimate(z.tolist(), R.reshape(-1).tolist(), t, t, 1, extent, orientation, 1.0, "confirmed", [robot]), None, 0.0
    x, P = np.asarray(est.position, float), est.P
    S = P + R; nu = z - x
    d2 = float(nu @ np.linalg.solve(S, nu))
    if d2 > gate and float(np.linalg.norm(nu)) > min_move_m:
        new = PoseEstimate(z.tolist(), R.reshape(-1).tolist(), t, t, 1, extent, orientation, 1.0, "confirmed", [robot])
        return new, est, d2
    K = P @ np.linalg.inv(S)
    x2 = x + K @ nu; P2 = (np.eye(3) - K) @ P; P2 = 0.5 * (P2 + P2.T)
    ext = extent if extent is not None else est.extent
    if extent is not None and est.extent is not None:     # running mean of extents
        ext = ((np.asarray(est.extent) * est.n_obs + np.asarray(extent)) / (est.n_obs + 1)).tolist()
    obs = est.observers + ([robot] if robot not in est.observers else [])
    return PoseEstimate(x2.tolist(), P2.reshape(-1).tolist(), max(t, est.last_seen), est.first_seen, est.n_obs + 1, ext,
                        orientation if orientation is not None else est.orientation, 1.0, "confirmed", obs, 0), None, d2


def in_view(view: ViewObservation, cam_pos: np.ndarray, cam_R: np.ndarray, point: Sequence[float]) -> bool:
    """Point (map frame) inside the camera frustum (optical frame +z forward) and range limits."""
    pc = cam_R.T @ (np.asarray(point, float) - cam_pos)
    if pc[2] <= 0:
        return False
    rng = float(np.linalg.norm(pc))
    if rng < view.min_range_m or rng > view.max_range_m:
        return False
    return abs(math.degrees(math.atan2(pc[0], pc[2]))) <= view.hfov_deg / 2 and abs(math.degrees(math.atan2(pc[1], pc[2]))) <= view.vfov_deg / 2


# ---------------- regions ----------------
def polygon_area(poly: Sequence[Sequence[float]]) -> float:
    return 0.5 * abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))))


def point_in_polygon(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1:
            inside = not inside
    return inside


def bbox_polygon(x0, y0, x1, y1) -> List[List[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


@dataclass
class Region:
    id: str
    polygon: List[List[float]]
    z_range: Optional[List[float]] = None

    @property
    def area(self) -> float:
        return polygon_area(self.polygon)

    def contains(self, p: Sequence[float]) -> bool:
        if self.z_range is not None and not (self.z_range[0] <= p[2] <= self.z_range[1]):
            return False
        return point_in_polygon(p[0], p[1], self.polygon)

    @property
    def bbox(self) -> Tuple[List[float], List[float]]:
        xs = [v[0] for v in self.polygon]; ys = [v[1] for v in self.polygon]
        z0, z1 = self.z_range if self.z_range else (-1e3, 1e3)
        return [min(xs), min(ys), z0], [max(xs), max(ys), z1]


def region_for(p: Sequence[float], regions: Dict[str, Region]) -> Optional[str]:
    hits = [r for r in regions.values() if r.contains(p)]
    return min(hits, key=lambda r: r.area).id if hits else None
