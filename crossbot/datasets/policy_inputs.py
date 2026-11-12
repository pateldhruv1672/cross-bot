"""Policy-input representations for the paper strategies S3, S4 and S5 (docs/strategies/policy.md).

Everything here is an OPTIONAL, explicitly selected view of a crossbot-episode/v1 recording; with no configuration the
LeRobot export (``lerobot_export.export``) is unchanged.

S3  EEF-origin pointmap (SeeR-style): colour-aligned metric depth -> 3-D points in the colour optical frame -> the
    acting arm's TCP frame. Exported for image encoders as ``observation.images.<cam>_pointmap`` with the fixed,
    image-independent encoding ``pointmap-eef-sqrt8-v1``; the exact float pointmap is also available at load time from
    an ``rgbd`` export (``eef_pointmap_from_item``).
S4  Gripper-frame state/actions (ZETA-style) vs joint space: state = TCP pose in the arm base frame (position + 6-D
    rotation) + gripper; action = SE(3) delta from the current TCP to the commanded TCP, expressed in the CURRENT TCP
    frame (translation + rotation vector) + commanded gripper. Both poses come from forward kinematics of the cuRobo
    URDF (``configs/curobo/xarm7_gripper.urdf``, link_base -> link_tcp), so the delta is base-independent. The pose
    conversion is exactly invertible (``compose_delta``); joint targets need IK (``ik_dls``), which is approximate and
    reported as such.
S5  Gripper mask on/off: Cloak's own MuJoCo renderer (``tools/strategies/render_gripper_masks.py``, Cloak env) writes
    a per-episode sidecar of gripper pixel masks; with ``mask="cloak"`` the export dilates them like Cloak inference
    (``k=16`` over the union) and paints masked wrist pixels black. The raw masks stay in the sidecar for patch-level
    masking in openpi.

Frames: ``arms.<a>.tcp_pos/tcp_quat`` (quaternion w,x,y,z) and ``T_world_cam`` share one frame per episode (table-local
on multitable recordings). FK(q) reproduces the recorded TCP up to one constant transform per arm (validated on the
press QA recordings: <= 0.012 mm / 0.036 deg spread, docs/results/strategies/policy_2026-11-12.md).
Numpy only.
"""
from __future__ import annotations
import dataclasses, hashlib, json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

REPO = Path(__file__).resolve().parents[2]
XARM7_URDF = REPO / "configs" / "curobo" / "xarm7_gripper.urdf"
ARMS = ("left", "right")


# ----------------------------------------------------------------------------------------------- SO(3) / SE(3)
def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_wxyz(R) -> np.ndarray:
    """Shepperd's method; returns w >= 0."""
    R = np.asarray(R, float); t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(1.0 + t); q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]); q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]); q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]); q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q); q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def rotvec_to_R(v) -> np.ndarray:
    v = np.asarray(v, float); th = float(np.linalg.norm(v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if th < 1e-8:                                   # second-order series, exact to float precision here
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def R_to_rotvec(R) -> np.ndarray:
    """Log map via the unit quaternion (stable near 0 and near pi); angle in [0, pi]."""
    w, x, y, z = R_to_quat_wxyz(R)
    s = np.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return np.array([2 * x, 2 * y, 2 * z])
    return 2.0 * np.arctan2(s, w) / s * np.array([x, y, z])


def rot6d(R) -> np.ndarray:
    """Continuous 6-D rotation (Zhou et al. 2019): first two columns, column-major."""
    R = np.asarray(R, float)
    return np.r_[R[:, 0], R[:, 1]]


def rot6d_to_R(r6) -> np.ndarray:
    a, b = np.asarray(r6[:3], float), np.asarray(r6[3:6], float)
    x = a / np.linalg.norm(a); b = b - x * (x @ b); y = b / np.linalg.norm(b)
    return np.stack([x, y, np.cross(x, y)], 1)


def T_from(pos, R) -> np.ndarray:
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    return T


def T_inv(T) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    return T_from(-R.T @ p, R.T)


def tcp_pose(arm_state) -> np.ndarray:
    """Recorded TCP pose (episode frame) from ``arms.<a>`` (tcp_pos, tcp_quat w,x,y,z)."""
    return T_from(arm_state["tcp_pos"], quat_wxyz_to_R(arm_state["tcp_quat"]))


# ----------------------------------------------------------------------------------------------- kinematics
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class XArm7Kinematics:
    """Serial chain link_base -> ``tip`` parsed from the cuRobo xArm-7 URDF (the planner's model). 7 revolute arm
    joints; fixed joints compose; gripper joints are not on the chain to link_tcp."""

    def __init__(self, urdf: Path = XARM7_URDF, base: str = "link_base", tip: str = "link_tcp"):
        root = ET.parse(str(urdf)).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], tip
        while link != base:
            j = by_child[link]; chain.append(j); link = j.find("parent").get("link")
        self.joints: List[Tuple[np.ndarray, Optional[np.ndarray], str]] = []
        for j in reversed(chain):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
            ax = j.find("axis")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if (j.get("type") == "revolute" and ax is not None) else None
            self.joints.append((T_from(xyz, _rpy(*rpy)), None if axis is None else axis / np.linalg.norm(axis), j.get("name")))
        self.names = [n for _, a, n in self.joints if a is not None]
        if len(self.names) != 7:
            raise ValueError(f"expected 7 revolute joints on {base}->{tip}, got {self.names}")
        self.urdf_sha256 = hashlib.sha256(Path(urdf).read_bytes()).hexdigest()

    def fk(self, q, return_frames: bool = False):
        T = np.eye(4); k = 0; frames = []
        for A, axis, _ in self.joints:
            T = T @ A
            if axis is not None:
                frames.append((T[:3, 3].copy(), T[:3, :3] @ axis))
                T = T @ T_from(np.zeros(3), rotvec_to_R(axis * float(q[k]))); k += 1
        return (T, frames) if return_frames else T

    def jacobian(self, q) -> Tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian (6x7, [linear; angular]) of the tip in the base frame."""
        T, frames = self.fk(q, True)
        J = np.zeros((6, 7))
        for i, (p, z) in enumerate(frames):
            J[:3, i] = np.cross(z, T[:3, 3] - p); J[3:, i] = z
        return T, J

    def ik_dls(self, T_target, q_seed, iters: int = 200, lam: float = 1e-4, tol: float = 1e-9) -> Tuple[np.ndarray, Dict[str, float]]:
        """Damped least squares from ``q_seed`` (no joint limits; the 7-DOF null space is resolved by minimum-norm
        steps from the seed). Returns (q, {pos_err_m, rot_err_rad, iters})."""
        q = np.asarray(q_seed, float).copy()
        for it in range(iters):
            T, J = self.jacobian(q)
            e = np.r_[T_target[:3, 3] - T[:3, 3], R_to_rotvec(T_target[:3, :3] @ T[:3, :3].T)]
            if e @ e < tol * tol:
                break
            q += J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        T = self.fk(q)
        return q, {"pos_err_m": float(np.linalg.norm(T_target[:3, 3] - T[:3, 3])),
                   "rot_err_rad": float(np.linalg.norm(R_to_rotvec(T_target[:3, :3] @ T[:3, :3].T))), "iters": it + 1}


_KIN: Optional[XArm7Kinematics] = None


def kinematics() -> XArm7Kinematics:
    global _KIN
    if _KIN is None:
        _KIN = XArm7Kinematics()
    return _KIN


# ----------------------------------------------------------------------------------------------- S4 gripper frame
def delta_in_current_frame(T_cur, T_tgt) -> np.ndarray:
    """[dx, dy, dz, rx, ry, rz]: T_cur^-1 T_tgt as translation + rotation vector, both in the CURRENT TCP frame."""
    D = T_inv(T_cur) @ T_tgt
    return np.r_[D[:3, 3], R_to_rotvec(D[:3, :3])]


def compose_delta(T_cur, delta) -> np.ndarray:
    """Exact inverse of ``delta_in_current_frame``: T_tgt = T_cur (t, exp(r))."""
    return T_cur @ T_from(np.asarray(delta[:3], float), rotvec_to_R(delta[3:6]))


def gripper_frame_names(arms: Sequence[str] = ARMS) -> Tuple[List[str], List[str]]:
    st = [f"{a}_tcp_{c}" for a in arms for c in ("x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32", "gripper")]
    st = [n for n in st]
    act = [f"{a}_{c}" for a in arms for c in ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")]
    return st, act


def gripper_frame_values(row: Dict[str, Any], kin: Optional[XArm7Kinematics] = None, arms: Sequence[str] = ARMS) -> Dict[str, np.ndarray]:
    """S4 view of one recorded step. State per arm: TCP pose in the arm base frame from FK(q_measured) (xyz +
    6-D rotation) + measured gripper (10). Action per arm: delta from FK(q_measured) to FK(q_commanded) in the current
    TCP frame (translation + rotation vector) + commanded gripper (7). Missing action -> NaN."""
    kin = kin or kinematics()
    st, act = [], []
    for a in arms:
        s = row["arms"][a]; Tc = kin.fk(s["q"])
        st += list(Tc[:3, 3]) + list(rot6d(Tc[:3, :3])) + [float(s["gripper"])]
        ac = (row.get("action") or {}).get(a)
        if ac and ac.get("q") is not None:
            act += list(delta_in_current_frame(Tc, kin.fk(ac["q"]))) + [float(ac["gripper"])]
        else:
            act += [np.nan] * 7
    return {"observation.state": np.asarray(st, np.float32), "action": np.asarray(act, np.float32)}


def joint_targets_from_gripper_frame(q_meas: Sequence[float], action7: Sequence[float], kin: Optional[XArm7Kinematics] = None):
    """Deployment path for one arm: gripper-frame action -> absolute TCP target (exact) -> joint targets (IK, seeded
    with the measured joints). Returns (q_target, gripper, ik_info)."""
    kin = kin or kinematics()
    T_tgt = compose_delta(kin.fk(q_meas), np.asarray(action7[:6], float))
    q, info = kin.ik_dls(T_tgt, q_meas)
    return q, float(action7[6]), info


def gripper_frame_action_mask(arms_acting: Optional[Sequence[str]], arms: Sequence[str] = ARMS) -> np.ndarray:
    m = np.ones(7 * len(arms), np.float32)
    if arms_acting:
        m[:] = 0
        for a in arms_acting:
            i = list(arms).index(a); m[7 * i: 7 * i + 7] = 1
    return m


# ----------------------------------------------------------------------------------------------- S3 pointmap
POINTMAP = {"name": "pointmap-eef-sqrt8-v1", "source": "aligned_mm (colour optical frame, K_color) -> acting-arm TCP frame",
            "range_m": 1.5, "d_min_m": 0.15, "d_max_m": 2.5,
            "encoding": "per axis c (m, TCP frame): e = 128 + round(127 * sign(c) * sqrt(min(|c|, R) / R)), e in 1..255; "
                        "invalid depth (outside [d_min, d_max] or 0) -> (0, 0, 0). Decode: c = sign(e-128) R ((e-128)/127)^2",
            "validity": "same depth range as depth3-v1, so B1 (depth3) and B2 (pointmap) see the same valid pixels",
            "dtype": "uint8 RGB-like image (lossless PNG); fixed constants, never per-image normalisation"}


def backproject(aligned_mm: np.ndarray, K: np.ndarray, d_min: float = POINTMAP["d_min_m"], d_max: float = POINTMAP["d_max_m"]):
    """Colour-aligned depth (uint16 mm) -> points in the colour optical frame (+X right, +Y down, +Z forward)."""
    z = np.asarray(aligned_mm, np.float64) * 1e-3
    v, u = np.indices(z.shape, dtype=np.float64)
    xyz = np.stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z), -1)
    valid = (z >= d_min) & (z <= d_max)
    return xyz, valid


def eef_pointmap(aligned_mm: np.ndarray, K: np.ndarray, T_ref_cam: np.ndarray, T_ref_eef: np.ndarray):
    """Float pointmap (H, W, 3, metres) in the EEF (TCP) frame + validity; invalid points are NaN."""
    xyz, valid = backproject(aligned_mm, K)
    T = T_inv(T_ref_eef) @ T_ref_cam
    p = xyz @ T[:3, :3].T + T[:3, 3]
    p[~valid] = np.nan
    return p.astype(np.float32), valid


def encode_pointmap(p: np.ndarray, valid: np.ndarray, R: float = POINTMAP["range_m"]) -> np.ndarray:
    c = np.nan_to_num(np.asarray(p, np.float64))
    s = np.sign(c) * np.sqrt(np.minimum(np.abs(c), R) / R)
    e = np.clip(128 + np.rint(127 * s), 1, 255).astype(np.uint8)
    e[~valid] = 0
    return e


def decode_pointmap(e: np.ndarray, R: float = POINTMAP["range_m"]) -> Tuple[np.ndarray, np.ndarray]:
    e = np.asarray(e)
    valid = (e != 0).all(-1)
    s = (e.astype(np.float64) - 128) / 127
    p = np.sign(s) * s * s * R
    p[~valid] = np.nan
    return p.astype(np.float32), valid


def quantization_bound(c: np.ndarray, R: float = POINTMAP["range_m"]) -> np.ndarray:
    """Max |decode(encode(c)) - c| for |c| <= R: half a code step in sqrt space, mapped back."""
    s = np.sqrt(np.minimum(np.abs(c), R) / R); h = 0.5 / 127
    return R * ((s + h) ** 2 - s ** 2) + 1e-9


def eef_pointmap_from_item(item: Dict[str, Any], cam: str, arm: str) -> Tuple[np.ndarray, np.ndarray]:
    """Loader option: exact float EEF pointmap from one item of an ``rgbd`` LeRobot export (aligned depth, K_color,
    T_world_color and aux.ee_pose_world are all exported). Works on numpy arrays or torch tensors."""
    g = lambda k: np.asarray(item[k].numpy() if hasattr(item[k], "numpy") else item[k])
    d = g(f"observation.images.{cam}_depth_aligned"); d = d.reshape(d.shape[-2], d.shape[-1])
    K = g(f"camera.{cam}.K_color").reshape(3, 3); Tc = g(f"camera.{cam}.T_world_color").reshape(4, 4)
    ee = g("aux.ee_pose_world").reshape(-1); i = ARMS.index(arm) * 7
    Te = T_from(ee[i:i + 3], quat_wxyz_to_R(ee[i + 3:i + 7]))
    return eef_pointmap(d, K.astype(np.float64), Tc.astype(np.float64), Te)


def acting_arm(ep: Dict[str, Any], row: Dict[str, Any]) -> Optional[str]:
    """Explicit records only: the clip's skill arms, else the step's acting_arm, else meta.scene.goal.arm."""
    arms = (ep.get("skill") or {}).get("arms")
    if arms and len(arms) == 1 and arms[0] in ARMS:
        return arms[0]
    a = row.get("acting_arm")
    if a in ARMS:
        return a
    g = ((ep["meta"].get("scene") or {}).get("goal") or {}).get("arm")
    return g if g in ARMS else None


# ----------------------------------------------------------------------------------------------- S5 masks
MASK = {"name": "cloak-xarm7-mask-v1", "renderer": "Cloak XArm7MaskRenderer (MuJoCo, Menagerie xArm-7 + xArm gripper)",
        "cam_to_gripper": "Cloak XARM7_CAM_TO_GRIPPER_LEFT/RIGHT (UFactory Camera Stand 2, nominal)",
        "gripper": "recorded arms.<a>.gripper in [0, 1], 0 = open, 1 = closed (same wire convention as Cloak xarm7)",
        "dilation_k": 16, "fill_rgb": [0, 0, 0],
        "applied": "export paints dilate(mask, k x k) black in the wrist RGB; raw masks kept in the sidecar"}


def mask_sidecar_path(mask_root, ep: Dict[str, Any]) -> Path:
    man = ep["dir"] / "manifest.json"
    tag = hashlib.sha256(man.read_bytes()).hexdigest()[:16] if man.exists() else "nomanifest"
    return Path(mask_root) / f"{ep['meta'].get('episode') or ep['dir'].name}__{tag}.npz"


def load_mask_sidecar(mask_root, ep: Dict[str, Any]) -> Dict[str, Any]:
    p = mask_sidecar_path(mask_root, ep)
    if not p.exists():
        raise FileNotFoundError(f"no gripper-mask sidecar {p} (run tools/strategies/render_gripper_masks.py)")
    z = np.load(p, allow_pickle=False)
    info = json.loads(str(z["info"]))
    n = ep.get("source_steps", len(ep["rows"]))
    if info["steps"] != n:
        raise ValueError(f"{p.name}: sidecar has {info['steps']} steps, episode {n}")
    return {"info": info, "masks": {c: np.unpackbits(z[c], axis=-1)[..., : info["width"]].astype(bool) for c in info["cameras"]}}


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return mask
    import cv2
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def apply_mask(rgb: np.ndarray, mask: np.ndarray, k: int = MASK["dilation_k"], fill=MASK["fill_rgb"]) -> Tuple[np.ndarray, float]:
    m = dilate(mask, k)
    out = rgb.copy(); out[m] = fill
    return out, float(m.mean())


# ----------------------------------------------------------------------------------------------- export config
@dataclasses.dataclass(frozen=True)
class PolicyInputs:
    """Selectable policy-input condition for ``lerobot_export.export``. Defaults reproduce the unchanged export."""
    state_action: str = "joint"              # "joint" | "gripper_frame"                         (S4)
    pointmap: bool = False                   # add observation.images.<cam>_pointmap              (S3, B2)
    pointmap_cams: Optional[Tuple[str, ...]] = None   # None = every camera
    mask: str = "off"                        # "off" | "cloak"                                     (S5)
    mask_root: Optional[str] = None
    mask_cams: Tuple[str, ...] = ("left_wrist", "right_wrist")

    def __post_init__(self):
        if self.state_action not in ("joint", "gripper_frame"):
            raise ValueError(self.state_action)
        if self.mask not in ("off", "cloak"):
            raise ValueError(self.mask)
        if self.mask == "cloak" and not self.mask_root:
            raise ValueError("mask='cloak' needs mask_root (sidecar directory)")

    @property
    def is_default(self) -> bool:
        return self.state_action == "joint" and not self.pointmap and self.mask == "off"

    def describe(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["pointmap_encoding"] = POINTMAP if self.pointmap else None
        d["mask_spec"] = MASK if self.mask != "off" else None
        if self.state_action == "gripper_frame":
            k = kinematics()
            d["kinematics"] = {"urdf": str(XARM7_URDF.relative_to(REPO)), "urdf_sha256": k.urdf_sha256, "chain": "link_base -> link_tcp",
                               "state": "TCP pose in arm base frame (xyz + 6-D rotation) + measured gripper, per arm",
                               "action": "T_tcp(q_meas)^-1 T_tcp(q_cmd): translation + rotation vector in the current TCP frame + commanded gripper, per arm",
                               "inverse": "compose_delta exact; joints via ik_dls seeded at q_meas (approximate)"}
        return d

    def features(self, meta: Dict[str, Any], feats: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if self.is_default:
            return feats
        f = dict(feats)
        if self.state_action == "gripper_frame":
            st, act = gripper_frame_names()
            f["aux.joint_state"] = {**feats["observation.state"]}
            f["aux.joint_action"] = {**feats["action"]}
            f["observation.state"] = {"dtype": "float32", "shape": (len(st),), "names": st}
            f["action"] = {"dtype": "float32", "shape": (len(act),), "names": act}
            f["aux.action_mask"] = {"dtype": "float32", "shape": (len(act),), "names": act}
        if self.pointmap:
            for cam, cm in meta["cameras"].items():
                if self.pointmap_cams is None or cam in self.pointmap_cams:
                    w, h = (int(cm["size"][0]), int(cm["size"][1])) if "size" in cm else (int(cm["width"]), int(cm["height"]))
                    f[f"observation.images.{cam}_pointmap"] = {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"],
                                                               "info": {"model_input_encoding": POINTMAP["name"]}}
        if self.mask != "off":
            cams = [c for c in self.mask_cams if c in meta["cameras"]]
            f["aux.mask_fraction"] = {"dtype": "float32", "shape": (len(cams),), "names": cams}
        return f

    def apply(self, ep: Dict[str, Any], i: int, row: Dict[str, Any], npz, f: Dict[str, Any], sidecar: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Transform one already-built frame dict ``f`` (lerobot_export.frame_dict) in place."""
        if self.is_default:
            return f
        meta = ep["meta"]
        if self.state_action == "gripper_frame":
            f["aux.joint_state"] = f["observation.state"]; f["aux.joint_action"] = f["action"]
            f.update(gripper_frame_values(row))
            f["aux.action_mask"] = gripper_frame_action_mask((ep.get("skill") or {}).get("arms"))
        if self.pointmap:
            arm = acting_arm(ep, row)
            if arm is None:
                raise ValueError(f"{ep['dir'].name}: no explicit acting arm for the EEF pointmap")
            Te = tcp_pose(row["arms"][arm])
            for cam, cm in meta["cameras"].items():
                if self.pointmap_cams is None or cam in self.pointmap_cams:
                    from crossbot.datasets.lerobot_export import K3, T_color   # local import: no cycle at module load
                    p, v = eef_pointmap(npz[f"{cam}_aligned_mm"], K3(cm["K_color"]), T_color(row["T_world_cam"][cam]), Te)
                    f[f"observation.images.{cam}_pointmap"] = encode_pointmap(p, v)
        if self.mask != "off":
            if sidecar is None:
                raise ValueError("mask='cloak' needs the episode's mask sidecar")
            src_i = ep.get("start", 0) + i
            fr = []
            for cam in [c for c in self.mask_cams if c in meta["cameras"]]:
                img, frac = apply_mask(np.asarray(f[f"observation.images.{cam}"]), sidecar["masks"][cam][src_i])
                f[f"observation.images.{cam}"] = img; fr.append(frac)
            f["aux.mask_fraction"] = np.asarray(fr, np.float32)
        return f
