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
import dataclasses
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
    independent_std: Optional[Any] = None     # per-view random noise (m, scalar or per-axis [sx,sy,sz]), independent between views, e.g. perception
                                              # measurement_sigma_m; the rest of the covariance is treated as view bias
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
        C = _cov3(self.covariance, self.position_std)
        if self.independent_std is not None:
            s = np.broadcast_to(np.asarray(self.independent_std, float).reshape(-1), (3,)) if np.size(self.independent_std) in (1, 3) else None
            if s is None or not np.all(np.isfinite(s)) or np.any(s < 0) or float((s ** 2).max()) > float(np.linalg.eigvalsh(C).max()) * (1 + 1e-9):
                raise ObservationError("independent_std must be a finite scalar or 3 per-axis values, >= 0 and no larger than the total position uncertainty")

    def independent_cov(self) -> Optional[np.ndarray]:
        """Independent part of the covariance (diag of independent_std^2), scaled down if needed so it never exceeds the
        total covariance in any direction."""
        if self.independent_std is None:
            return None
        C = _cov3(self.covariance, self.position_std)
        D = np.diag(np.broadcast_to(np.asarray(self.independent_std, float).reshape(-1), (3,)) ** 2)
        Li = np.linalg.inv(np.linalg.cholesky(C))
        lam = float(np.linalg.eigvalsh(Li @ D @ Li.T).max())
        return D if lam <= 1.0 else D / lam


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
    streams: Optional[Dict[str, Dict[str, Any]]] = None   # per robot/sensor sufficient statistics (see combine_streams)
    extent_max: Optional[List[float]] = None              # largest observed size per axis (lower bound of the object)
    pending: Optional[Dict[str, Any]] = None              # relocation candidate awaiting confirmation (see fuse)
    recent: Optional[List[Dict[str, Any]]] = None         # dynamic entities: observations in the last window_s (see track)

    @property
    def P(self) -> np.ndarray:
        return np.asarray(self.cov, float).reshape(3, 3)

    @property
    def std(self) -> float:
        return float(math.sqrt(max(np.trace(self.P) / 3.0, 0.0)))


def floor_cov(P: np.ndarray, min_std_m: float) -> np.ndarray:
    """Clamp every principal standard deviation to at least min_std_m (no estimate is better than the sensor model)."""
    if not min_std_m:
        return P
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    return (V * np.maximum(w, min_std_m ** 2)) @ V.T


def _zeros(n):
    return [0.0] * n


def _stream_add(st: Optional[Dict[str, Any]], z: np.ndarray, R: np.ndarray, Ri: np.ndarray) -> Dict[str, Any]:
    """Accumulate one view into a sensor stream: information-weighted mean of the views, running mean of the
    view-correlated (dependent) and independent covariance parts."""
    st = dict(st) if st else {"n": 0, "lam": _zeros(9), "eta": _zeros(3), "cdep": _zeros(9), "cind": _zeros(9)}
    n = int(st["n"]); Rinv = np.linalg.inv(R)
    lam = np.asarray(st["lam"], float).reshape(3, 3) + Rinv
    eta = np.asarray(st["eta"], float) + Rinv @ z
    cdep = (np.asarray(st["cdep"], float).reshape(3, 3) * n + (R - Ri)) / (n + 1)
    cind = (np.asarray(st["cind"], float).reshape(3, 3) * n + Ri) / (n + 1)
    return {"n": n + 1, "lam": lam.reshape(-1).tolist(), "eta": eta.tolist(), "cdep": cdep.reshape(-1).tolist(), "cind": cind.reshape(-1).tolist()}


def _stream_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    na, nb = int(a["n"]), int(b["n"]); n = na + nb
    avg = lambda k: ((np.asarray(a[k], float) * na + np.asarray(b[k], float) * nb) / n).tolist()
    return {"n": n, "lam": (np.asarray(a["lam"], float) + np.asarray(b["lam"], float)).tolist(),
            "eta": (np.asarray(a["eta"], float) + np.asarray(b["eta"], float)).tolist(), "cdep": avg("cdep"), "cind": avg("cind")}


def _legacy_stream(est: "PoseEstimate") -> Dict[str, Any]:
    """An estimate written before per-sensor streams existed: one stream, its covariance treated as dependent."""
    P = est.P; L = np.linalg.inv(P)
    return {"n": max(int(est.n_obs), 1), "lam": L.reshape(-1).tolist(), "eta": (L @ np.asarray(est.position, float)).tolist(),
            "cdep": P.reshape(-1).tolist(), "cind": _zeros(9)}


def combine_streams(streams: Dict[str, Dict[str, Any]], min_std_m: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Views within one sensor stream share its viewpoint bias, so a stream contributes
    P_s = mean dependent covariance + mean independent covariance / n_s around its information-weighted mean.
    Different streams (robots / sensors) are fused as independent estimates. Order-independent."""
    I = np.zeros((3, 3)); v = np.zeros(3)
    for st in streams.values():
        n = int(st["n"])
        xm = np.linalg.solve(np.asarray(st["lam"], float).reshape(3, 3), np.asarray(st["eta"], float))
        Ps = np.asarray(st["cdep"], float).reshape(3, 3) + np.asarray(st["cind"], float).reshape(3, 3) / n
        Ps = 0.5 * (Ps + Ps.T)
        Pinv = np.linalg.inv(Ps)
        I += Pinv; v += Pinv @ xm
    P = np.linalg.inv(I)
    return P @ v, floor_cov(0.5 * (P + P.T), min_std_m)


def stream_key(robot: str, sensor: str) -> str:
    return f"{robot}/{sensor}"


def merge_estimates(keep: "PoseEstimate", other: "PoseEstimate", min_std_m: float = 0.003) -> "PoseEstimate":
    """Combine two estimates of the same physical object (entity merge). Streams with the same key are pooled."""
    streams = {k: dict(v) for k, v in (keep.streams or {"_legacy:keep": _legacy_stream(keep)}).items()}
    for k, v in (other.streams or {"_legacy:other": _legacy_stream(other)}).items():
        streams[k] = _stream_merge(streams[k], v) if k in streams else dict(v)
    x, P = combine_streams(streams, min_std_m)
    return PoseEstimate(x.tolist(), P.reshape(-1).tolist(), max(keep.last_seen, other.last_seen), min(keep.first_seen, other.first_seen),
                        keep.n_obs + other.n_obs, keep.extent or other.extent, keep.orientation or other.orientation, 1.0, "confirmed",
                        sorted(set(keep.observers) | set(other.observers)), 0, streams=streams,
                        extent_max=_max_extent(keep.extent_max or keep.extent, other.extent_max or other.extent))


def _shape_cov(size) -> Tuple[np.ndarray, float]:
    """View-dependent spread of a visible-surface centroid: anywhere within the object's (lower-bound) size.
    Gate-only term; it is not added to the fused estimate."""
    half = 0.5 * np.abs(np.asarray(size, float).reshape(3))
    return np.diag(half ** 2), float(half.max())


def _max_extent(a, b):
    if a is None:
        return None if b is None else [float(v) for v in b]
    if b is None:
        return [float(v) for v in a]
    return [float(max(x, y)) for x, y in zip(a, b)]


def fuse(est: Optional[PoseEstimate], z: np.ndarray, R: np.ndarray, t: float, robot: str, extent=None, orientation=None,
         min_move_m: float = 0.15, gate: float = CHI2_3_999, mode: str = "per_sensor", min_std_m: float = 0.003,
         R_ind: Optional[np.ndarray] = None, sensor: str = "", confirm: int = 2) -> Tuple[PoseEstimate, Optional[PoseEstimate], float]:
    """Static-object update.
    mode='per_sensor' (default): views from one robot/sensor stream share a viewpoint bias and are not independent
      (perception reported 116 Kalman updates of one cube collapsing to 1.1 mm sigma while its visible-surface centroid
      carries a 1-2 cm view bias). R_ind is the part of R that IS independent between views (perception's per-view
      measurement noise); only that part averages down within a stream. R_ind=None: all of R is view bias (safe default).
      Streams are fused as independent; the result does not depend on the order of the views.
    mode='kalman': every view independent (R_ind = R), for data known to be independent.
    Relocation: a visible-surface centroid can lie anywhere on the object (chair legs vs seat moved it about 0.4 m in the
    Go2 v5 replay), so the gate adds the object's largest observed size (extent_max, half per axis) to P + R and the
    minimum move becomes max(min_move_m, half the largest size). A gate-failing observation is HELD as a relocation
    candidate (est.pending) and is not fused; the move is committed only when `confirm` consecutive gate-failing
    observations agree with each other (1 if view evidence already says the object is possibly_moved/missing). An
    observation consistent with the current estimate discards the candidate.
    Results are clamped to min_std_m. Returns (new estimate, closed segment if relocated, mahalanobis^2); a held
    observation returns the unchanged estimate with est.pending['t'] == t."""
    R = 0.5 * (np.asarray(R, float) + np.asarray(R, float).T)
    if mode == "kalman":
        Ri = R
    elif mode == "per_sensor":
        Ri = np.zeros((3, 3)) if R_ind is None else 0.5 * (np.asarray(R_ind, float) + np.asarray(R_ind, float).T)
    else:
        raise ValueError(f"unknown fusion mode {mode!r}")
    key = stream_key(robot, sensor)
    if est is None:
        streams = {key: _stream_add(None, z, R, Ri)}
        return PoseEstimate(z.tolist(), floor_cov(R, min_std_m).reshape(-1).tolist(), t, t, 1, extent, orientation, 1.0, "confirmed", [robot],
                            streams=streams, extent_max=_max_extent(None, extent)), None, 0.0
    x, P = np.asarray(est.position, float), est.P
    size = est.extent_max or est.extent or extent
    Ssh, half = _shape_cov(size) if size is not None else (np.zeros((3, 3)), 0.0)
    nu = z - x
    d2 = float(nu @ np.linalg.solve(P + R + Ssh, nu))
    if d2 > gate and float(np.linalg.norm(nu)) > max(min_move_m, half):
        need = 1 if est.status in ("possibly_moved", "missing") else max(1, int(confirm))
        pend = est.pending
        agree = False
        if pend:
            zp, Rp = np.asarray(pend["position"], float), np.asarray(pend["cov"], float).reshape(3, 3)
            dz = z - zp
            agree = float(dz @ np.linalg.solve(Rp + R + Ssh, dz)) <= gate
        if agree:
            pstreams = {k: dict(v) for k, v in pend["streams"].items()}
            pstreams[key] = _stream_add(pstreams.get(key), z, R, Ri)
            count, first = int(pend["n"]) + 1, float(pend["first"])
            pobs = list(pend["observers"]) + ([robot] if robot not in pend["observers"] else [])
            pext = _max_extent(pend.get("extent_max"), extent)
        else:
            pstreams = {key: _stream_add(None, z, R, Ri)}
            count, first, pobs, pext = 1, t, [robot], _max_extent(None, extent)
        xp, Pp = combine_streams(pstreams, min_std_m)
        if count >= need:
            new = PoseEstimate(xp.tolist(), Pp.reshape(-1).tolist(), t, first, count, extent if extent is not None else est.extent,
                               orientation, 1.0, "confirmed", pobs, streams=pstreams, extent_max=pext or est.extent_max)
            return new, est, d2
        held = dataclasses.replace(est, pending={"position": xp.tolist(), "cov": Pp.reshape(-1).tolist(), "n": count, "first": first, "t": t,
                                                  "streams": pstreams, "observers": pobs, "extent_max": pext, "mahalanobis2": d2})
        return held, None, d2
    streams = {k: v for k, v in (est.streams or {"_legacy": _legacy_stream(est)}).items()}
    streams[key] = _stream_add(streams.get(key), z, R, Ri)
    x2, P2 = combine_streams(streams, min_std_m)
    ext = extent if extent is not None else est.extent
    if extent is not None and est.extent is not None:     # running mean of extents
        ext = ((np.asarray(est.extent) * est.n_obs + np.asarray(extent)) / (est.n_obs + 1)).tolist()
    obs = est.observers + ([robot] if robot not in est.observers else [])
    return PoseEstimate(x2.tolist(), P2.reshape(-1).tolist(), max(t, est.last_seen), est.first_seen, est.n_obs + 1, ext,
                        orientation if orientation is not None else est.orientation, 1.0, "confirmed", obs, 0, streams=streams,
                        extent_max=_max_extent(est.extent_max or est.extent, extent)), None, d2


def _window_estimate(recent: List[Dict[str, Any]], min_std_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Information-weighted mean of the windowed observations; covariance = their AVERAGE covariance, so repeated views
    within the window never make a moving person look more certain than one view."""
    W = [np.linalg.inv(np.asarray(r["R"], float).reshape(3, 3)) for r in recent]
    x = np.linalg.solve(sum(W), sum(w @ np.asarray(r["z"], float) for w, r in zip(W, recent)))
    P = sum(np.asarray(r["R"], float).reshape(3, 3) for r in recent) / len(recent)
    return x, floor_cov(0.5 * (P + P.T), min_std_m)


def track(est: Optional[PoseEstimate], z: np.ndarray, R: np.ndarray, t: float, robot: str, extent=None, orientation=None,
          sensor: str = "", window_s: float = 2.5, gate: float = CHI2_3_999, min_move_m: float = 0.15, min_std_m: float = 0.003,
          max_window: int = 64) -> Tuple[PoseEstimate, Optional[PoseEstimate], float]:
    """Last-seen pose for dynamic entities (people). No long-run fusion: the estimate is the weighted mean of the
    observations from the last `window_s` seconds (newest stamp as reference), its covariance their average. A gate
    failure (P + R + object size, minimum move max(min_move_m, size/2)) is a move at once, dated t, no confirmation hold;
    the old estimate is returned as the closed segment. Observations older than the window are counted but do not move
    the estimate. Same return shape as fuse()."""
    R = 0.5 * (np.asarray(R, float) + np.asarray(R, float).T)
    rec = {"t": float(t), "z": [float(v) for v in z], "R": R.reshape(-1).tolist(), "k": stream_key(robot, sensor)}

    def start():
        return PoseEstimate([float(v) for v in z], floor_cov(R, min_std_m).reshape(-1).tolist(), t, t, 1, extent, orientation, 1.0, "confirmed",
                            [robot], extent_max=_max_extent(None, extent), recent=[rec])
    if est is None:
        return start(), None, 0.0
    x, P = np.asarray(est.position, float), est.P
    size = est.extent_max or est.extent or extent
    Ssh, half = _shape_cov(size) if size is not None else (np.zeros((3, 3)), 0.0)
    nu = z - x
    d2 = float(nu @ np.linalg.solve(P + R + Ssh, nu))
    newest = max(float(t), float(est.last_seen))
    if t >= newest - window_s and d2 > gate and float(np.linalg.norm(nu)) > max(min_move_m, half):
        new = start()
        new.n_obs = est.n_obs + 1
        new.extent_max = _max_extent(est.extent_max, extent)
        return new, est, d2
    recent = [r for r in (est.recent or []) if r["t"] >= newest - window_s]
    if t >= newest - window_s:
        recent.append(rec)
    recent = sorted(recent, key=lambda r: r["t"])[-max_window:]
    if recent:
        x2, P2 = _window_estimate(recent, min_std_m)
    else:
        x2, P2 = x, P
    obs = est.observers + ([robot] if robot not in est.observers else [])
    ext = extent if extent is not None else est.extent
    return PoseEstimate(x2.tolist(), P2.reshape(-1).tolist(), newest, est.first_seen, est.n_obs + 1, ext,
                        orientation if orientation is not None else est.orientation, 1.0, "confirmed", obs, 0,
                        extent_max=_max_extent(est.extent_max, extent), recent=recent), None, d2


def is_held(est: Optional[PoseEstimate], t: float) -> bool:
    """True when fuse() held the observation at time t as a relocation candidate instead of fusing it."""
    return bool(est is not None and est.pending and est.pending.get("t") == t)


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
