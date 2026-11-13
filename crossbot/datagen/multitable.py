"""Multi-table layout for concurrent coffee-station data generation (pure numpy; no Isaac).

N copies of the xArm coffee station share one Isaac stage. Table i lives under /World/envs/env_<i>, translated by
`offset(i)` (no rotation), so every table keeps the station frame of scene.py locally: planner requests, obstacles,
button features, object poses and T_world_cam are TABLE-LOCAL (station frame); only the USD parent carries the offset,
which is recorded in each episode's meta. Each table gets its own coffee-machine pose (yaw + small translation of the
canonical layout.yaml pose); a pose is used only if the machine footprint stays on the table clear of the arm bases,
tray and stand (here) AND arm A can plan every button press and the cup-slot pose (planner precheck in
tools/datagen/multitable.py). Infeasible poses are logged and skipped, never forced.
"""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NOMINAL = (-0.72, -0.036, 0.0)          # envs/coffee_lab/layout.yaml xarm_station coffee_machine (x, y, facing deg)
NOMINAL_RIGHT = (0.72, -0.036, 180.0)   # mirror image on the east edge, front facing -x: arm A = right arm (Dhruv 12:56 PT)


def offsets(n: int, cols: int = 4, dx: float = 2.6, dy: float = 2.4) -> List[List[float]]:
    """World translation of table i: a cols x ceil(n/cols) grid centred on the origin (z = 0)."""
    rows = int(math.ceil(n / cols)); out = []
    for i in range(n):
        r, c = divmod(i, cols)
        out.append([round((c - (cols - 1) / 2) * dx, 4), round(((rows - 1) / 2 - r) * dy, 4), 0.0])
    return out


def table_geometry(x: float, y: float, facing: float, root: Path = ROOT) -> Dict:
    """randomize.station_geometry() with the machine at (x, y, facing): same feature/obstacle code path as the single
    station (CROSSBOT_MACHINE_POSE override), restored afterwards."""
    from crossbot.datagen import randomize
    old = os.environ.get("CROSSBOT_MACHINE_POSE")
    os.environ["CROSSBOT_MACHINE_POSE"] = f"{x},{y},{facing}"
    try:
        geo = randomize.station_geometry(root)
    finally:
        if old is None:
            os.environ.pop("CROSSBOT_MACHINE_POSE", None)
        else:
            os.environ["CROSSBOT_MACHINE_POSE"] = old
    if x > 0:          # machine on the RIGHT (east) edge: arm roles swap, so the arm-B-side fixtures mirror to the left
        geo["tray_nominal"] = [-float(geo["tray_nominal"][0]), float(geo["tray_nominal"][1])]
        geo["mirrored"] = {"machine_side": "right", "tray_nominal": geo["tray_nominal"], "lid_regions": MIRRORED_LID}
    return geo


# randomize.LID_NEAR / LID_STAGING put the staged lid on arm B's side, written for arm B = right. Mirrored (x -> -x) for
# right-side machines; applied around SceneSampler.sample() by mirrored_lid_regions().
MIRRORED_LID = {"LID_NEAR": {"r": (0.11, 0.15), "ang_deg": (180.0, 240.0)}, "LID_STAGING": {"x": (-0.40, -0.05), "y": (-0.05, 0.08)}}


class mirrored_lid_regions:
    """Context manager: temporarily mirror the sampler's lid staging regions (only if geo is mirrored)."""
    def __init__(self, geo):
        self.on = bool(geo.get("mirrored"))

    def __enter__(self):
        if self.on:
            from crossbot.datagen import randomize as R
            self.saved = (R.LID_NEAR, R.LID_STAGING); R.LID_NEAR, R.LID_STAGING = MIRRORED_LID["LID_NEAR"], MIRRORED_LID["LID_STAGING"]
        return self

    def __exit__(self, *exc):
        if self.on:
            from crossbot.datagen import randomize as R
            R.LID_NEAR, R.LID_STAGING = self.saved
        return False


def machine_corners(geo: Dict) -> np.ndarray:
    """Corners (4x2) of the machine footprint incl. the protruding drip tray, no margin."""
    from crossbot.datagen.randomize import machine_footprint
    c, half, yaw = machine_footprint(geo, margin=0.0)
    f = np.array([math.cos(yaw), math.sin(yaw)]); rt = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)])
    return np.array([c + sa * half[0] * rt + sb * half[1] * f for sa in (-1, 1) for sb in (-1, 1)])


def footprint_check(geo: Dict, edge_margin: float = 0.0, base_clear: float = 0.20, tray_clear: float = 0.02) -> Dict:
    """Static layout check (no planner): footprint on the table, clear of arm bases, the nominal tray and the stand clamp."""
    from crossbot.datagen.randomize import machine_footprint, _in_rect
    L, W = geo["table_size"]; cn = machine_corners(geo); why = []
    if np.any(np.abs(cn[:, 0]) > L / 2 - edge_margin) or np.any(np.abs(cn[:, 1]) > W / 2 - edge_margin):
        why.append("footprint off the table")
    c, half, yaw = machine_footprint(geo, margin=0.0)
    for s, b in geo["arm_bases"].items():
        if _in_rect(b, c, half, yaw, base_clear):
            why.append(f"within {base_clear} m of the {s} arm base")
    tn = np.asarray(geo["tray_nominal"], float)
    if _in_rect(tn, c, half, yaw, 0.22 + tray_clear):
        why.append("overlaps the nominal tray area")
    st = geo.get("stand")
    if st and _in_rect(np.asarray(st["joints"][0][:2], float), c, half, yaw, 0.06):
        why.append("overlaps the bird-eye stand clamp")
    return {"ok": not why, "why": why, "corners": cn.round(4).tolist()}


def candidate_poses(seed: int = 0, n: int = 64, yaw_deg=(-25.0, 25.0), dx=(-0.05, 0.12), dy=(-0.08, 0.10), side: str = "left") -> List[Tuple[float, float, float]]:
    """Nominal first, then n random (x, y, facing) around it; deterministic in `seed`. side='right' mirrors the machine to
    the east table edge (x and the x-offset range negated, facing 180 + yaw)."""
    rng = np.random.default_rng(seed); x0, y0, f0 = NOMINAL if side == "left" else NOMINAL_RIGHT; out = [(x0, y0, f0)]
    s = 1.0 if side == "left" else -1.0
    for _ in range(n):
        out.append((round(x0 + s * float(rng.uniform(*dx)), 3), round(y0 + float(rng.uniform(*dy)), 3), round(f0 + float(rng.uniform(*yaw_deg)), 1)))
    return out


def setup_sha_lf(path=None) -> str:
    """sha256 of setup.json with CRLF normalised to LF (the laptop's CRLF checkout hashes differently otherwise)."""
    from crossbot.datagen.randomize import setup_path
    raw = Path(path or setup_path()).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def split_group(seed: int, layout_id: str) -> str:
    """Every re-recording of the same scene seed on the same machine layout stays on one side of a split."""
    return f"mt:{layout_id}:seed{int(seed)}"
