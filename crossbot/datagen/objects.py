"""Object catalogue for the coffee-station tasks: procedural solids plus pinned scanned assets (configs/assets/*.json).

Every object is a simple solid the xArm parallel gripper (max opening ~0.085 m at the pads) can hold from the top or
the side. Dimensions are metres. `grasp` gives the closing width and the height of the grasp point above the object's
base; `collider` is what PhysX simulates (convex hull of the visual shape).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple
import numpy as np

GRIPPER_MAX_OPEN_M = 0.084          # xArm gripper pad gap at drive 0 (UFactory spec 86 mm stroke, pads ~1 mm in)

# Colour palette (linear RGB). 'heldout' colours are only used in the test split.
PALETTE: Dict[str, Tuple[float, float, float]] = {
    "white": (0.88, 0.88, 0.86), "red": (0.72, 0.10, 0.08), "blue": (0.10, 0.25, 0.70), "green": (0.12, 0.50, 0.20),
    "yellow": (0.90, 0.75, 0.10), "black": (0.04, 0.04, 0.045), "orange": (0.90, 0.40, 0.08), "teal": (0.05, 0.50, 0.50),
    "brown": (0.40, 0.24, 0.12), "pink": (0.90, 0.45, 0.60),
    "as_scanned": (0.85, 0.82, 0.76),     # pinned scanned asset: its own texture, never recoloured
}
HELDOUT_COLORS = ("pink", "teal")


def asset_config(asset_id: str) -> Dict:
    """configs/assets/<id>.json: pinned source, licence, measured geometry and fill variants (tools/assets/*_derive.py)."""
    import json, os, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    cfg = json.loads((root / "configs" / "assets" / f"{asset_id.lower()}.json").read_text())
    cache = os.environ.get(cfg["cache_env"]) or cfg["cache_default"]["win32" if sys.platform == "win32" else "linux"]
    cfg["cache_dir"] = str(Path(os.path.expanduser(cache)))
    return cfg


@dataclass
class ObjectFamily:
    name: str
    kind: str                       # cup | mug | cylinder | box
    size_ranges: Dict[str, Tuple[float, float]]
    mass_range: Tuple[float, float]
    colors: Tuple[str, ...]
    semantic: str
    words: Tuple[str, ...]          # words used in instructions


FAMILIES: Dict[str, ObjectFamily] = {
    "paper_cup": ObjectFamily("paper_cup", "cup", {"top_d": (0.070, 0.080), "bottom_d": (0.050, 0.058), "h": (0.085, 0.100)},
                              (0.015, 0.030), ("white", "red", "blue", "green", "brown", "pink"), "cup", ("cup", "paper cup", "coffee cup")),
    "ceramic_mug": ObjectFamily("ceramic_mug", "mug", {"d": (0.068, 0.076), "h": (0.080, 0.095)},
                                (0.20, 0.32), ("white", "red", "blue", "black", "yellow", "teal"), "cup", ("mug", "coffee mug", "cup")),
    # PalatialSim D00864 "To Go Cup" (CC-BY-4.0), split into an OPEN cup + separate lid (tools/assets/d00864_derive.py).
    # Fixed geometry: never scaled or recoloured. Dims are the measured outer profile (bottom ring, rim bead, brim height).
    "d00864_cup": ObjectFamily("d00864_cup", "cup_asset", {"top_d": (0.0751, 0.0751), "bottom_d": (0.0531, 0.0531), "h": (0.1002, 0.1002)},
                               (0.01606, 0.01606), ("as_scanned",), "cup", ("cup", "coffee cup", "paper cup", "to-go cup")),
    "d00864_lid": ObjectFamily("d00864_lid", "lid_asset", {"top_d": (0.0812, 0.0812), "bottom_d": (0.0812, 0.0812), "h": (0.0181, 0.0181)},
                               (0.00394, 0.00394), ("as_scanned",), "lid", ("lid", "cup lid", "coffee lid")),
    "sugar_jar": ObjectFamily("sugar_jar", "cylinder", {"d": (0.055, 0.068), "h": (0.090, 0.115)},
                              (0.12, 0.25), ("white", "yellow", "blue", "orange"), "container", ("sugar jar", "sugar container", "jar")),
    "milk_carton": ObjectFamily("milk_carton", "box", {"x": (0.055, 0.065), "y": (0.055, 0.065), "z": (0.120, 0.150)},
                                (0.15, 0.30), ("white", "blue", "red"), "container", ("milk carton", "milk", "carton")),
    "tea_box": ObjectFamily("tea_box", "box", {"x": (0.060, 0.075), "y": (0.045, 0.060), "z": (0.070, 0.090)},
                            (0.05, 0.12), ("green", "yellow", "red", "pink"), "box", ("tea box", "box of tea", "box")),
    "small_box": ObjectFamily("small_box", "box", {"x": (0.045, 0.065), "y": (0.045, 0.065), "z": (0.040, 0.070)},
                              (0.04, 0.10), ("orange", "blue", "green", "brown", "teal"), "box", ("small box", "box", "block")),
}


@dataclass
class ObjectInstance:
    id: str
    family: str
    kind: str
    dims: Dict[str, float]
    mass: float
    color: str
    rgb: Tuple[float, float, float]
    pos: List[float]                 # [x, y, z_base] station frame; z_base = bottom of the object
    yaw_deg: float
    role: str = "target"             # target | distractor
    grasp: Dict[str, float] = field(default_factory=dict)
    asset: Dict = field(default_factory=dict)   # pinned scanned asset: id, revision, usd, fill variant, payload (else empty)

    def height(self) -> float:
        return self.dims.get("h", self.dims.get("z", 0.0))

    def footprint_radius(self) -> float:
        if self.kind in ("cup", "mug", "cylinder", "cup_asset", "lid_asset"):
            r = max(self.dims.get("top_d", 0), self.dims.get("d", 0), self.dims.get("bottom_d", 0)) / 2
            return r + (0.03 if self.kind == "mug" else 0.0)      # mug handle
        return 0.5 * float(np.hypot(self.dims["x"], self.dims["y"]))

    def to_dict(self):
        return asdict(self)


def grasp_spec(kind: str, dims: Dict[str, float]) -> Dict[str, float]:
    """Top-down grasp: fingers close across the narrowest horizontal width, pads at `z` above the base."""
    if kind == "lid_asset":
        # D00864 lid: the raised dome (r 34.2-35.6 mm) spans 8-18 mm above the flange bottom; the flange/ceiling top is at
        # 7.2 mm. The xArm TCP (link_tcp) is 10 mm BEYOND the fingertips (finger collision z 95-162 mm vs TCP 172 mm in
        # xarm_gripper_base_link): the TCP height must be chosen for the tips, not for the pad centre.
        # (lid_v1 used z = 12.5 mm: the tips stayed above the dome and the gripper closed on air. lid_v2 used -1 mm: the
        # loaded arm sagged ~4 mm more, the tips struck the flange and pushed the lid 6 cm.) +3 mm: tips nominally 13 mm up,
        # ~9 mm with the observed sag, still above the 7.2 mm flange top. lid_v3 (+3 mm): the tips stopped on the flange's
        # upper lip (gripper stalled at 0.14) and the lid popped out on lift; +7 mm also failed (lid_v4). The collector now
        # corrects the measured TCP height before closing (sag), so the nominal -1 mm (tips 9 mm up, the whole 8-18 mm
        # dome band between the pads, 1.8 mm above the flange top) is used again.
        return {"width": 0.0690, "z": -0.001, "approach": "top", "axis_yaw_free": 1.0}
    if kind == "cup_asset":           # D00864: pads on the sleeve band (z 26-78 mm), measured cone + sleeve radius
        z = 0.062; width = 2 * (0.09749 * z + 0.02705 + 0.00114)
        return {"width": width, "z": z, "approach": "top", "axis_yaw_free": 1.0}
    if kind == "cup":
        h = dims["h"]; z = 0.62 * h                                   # upper-middle of a tapered cup
        width = dims["bottom_d"] + (dims["top_d"] - dims["bottom_d"]) * (z / h)
        return {"width": width, "z": z, "approach": "top", "axis_yaw_free": 1.0}
    if kind in ("mug", "cylinder"):
        h = dims["h"]
        return {"width": dims["d"], "z": max(0.035, 0.55 * h), "approach": "top", "axis_yaw_free": 1.0}
    # box: close across the shorter of x/y (in the object frame)
    w, axis = (dims["x"], 0.0) if dims["x"] <= dims["y"] else (dims["y"], 90.0)
    return {"width": w, "z": max(0.025, min(0.06, 0.6 * dims["z"])), "approach": "top", "axis_yaw_deg": axis, "axis_yaw_free": 0.0}


ASSET_FAMILIES = {"d00864_cup": ("D00864", "cup"), "d00864_lid": ("D00864", "lid")}


def asset_block(family: str, fill: str = "empty") -> Dict:
    """Everything an episode needs to identify the asset instance exactly (id, revision, file, fill variant, payload)."""
    aid, part = ASSET_FAMILIES[family]; cfg = asset_config(aid)
    from pathlib import Path
    usd = str(Path(cfg["cache_dir"]) / cfg["derived"][part]).replace("\\", "/")
    b = {"id": aid, "revision": cfg["revision"], "part": part, "usd": usd, "license": cfg["license"], "attribution": cfg["attribution"],
         "source_usd_sha256": cfg["source_usd_sha256"], "derive_tool": cfg["derived"]["tool"]}
    if part == "cup":
        fv = cfg["fill_variants"][fill]
        b.update({"fill": fill, "fillFraction": fv["fillFraction"], "liquid_volume_ml": fv["volume_ml"], "liquid_level_z_m": fv["level_z_m"],
                  "headspace_below_brim_m": fv["headspace_below_brim_m"], "payload_mass_kg": fv["payload_mass_kg"], "payload_com_m": fv["payload_com_m"],
                  "principal_inertia": fv["principal_inertia"], "liquid_model": cfg["liquid_model"], "liquid_density_kg_m3": cfg["liquid_density_kg_m3"],
                  "frame_base_z": 0.0})
    else:
        b.update({"mass_kg": cfg["lid"]["mass_kg"], "frame_base_z": cfg["lid"]["flange_bottom_z_m"]})
    return b


def set_fill(o: Dict, fill: str) -> Dict:
    """Switch an asset cup's fill variant (scene dict); mass follows the variant's payload."""
    o["asset"] = asset_block(o["family"], fill); o["mass"] = o["asset"]["payload_mass_kg"]; return o


def sample_instance(rng: np.random.Generator, family: str, oid: str, allow_colors=None, scale=(1.0, 1.0)) -> ObjectInstance:
    f = FAMILIES[family]
    s = 1.0 if f.kind.endswith("_asset") else float(rng.uniform(*scale))      # scanned assets keep their measured size
    dims = {k: float(rng.uniform(lo, hi)) * s for k, (lo, hi) in f.size_ranges.items()}
    if f.kind == "cup":
        dims["bottom_d"] = min(dims["bottom_d"], dims["top_d"] - 0.008)
    cols = [c for c in f.colors if allow_colors is None or c in allow_colors] or list(f.colors)
    color = str(rng.choice(cols))
    g = grasp_spec(f.kind, dims)
    if g["width"] > GRIPPER_MAX_OPEN_M - 0.012 and not f.kind.endswith("_asset"):   # keep >= 12 mm clearance when opening around it
        k = (GRIPPER_MAX_OPEN_M - 0.012) / g["width"]
        dims = {kk: v * k for kk, v in dims.items()}
        g = grasp_spec(f.kind, dims)
    inst = ObjectInstance(id=oid, family=family, kind=f.kind, dims=dims, mass=float(rng.uniform(*f.mass_range)), color=color,
                          rgb=PALETTE[color], pos=[0.0, 0.0, 0.0], yaw_deg=0.0, grasp=g)
    if family in ASSET_FAMILIES:
        inst.asset = asset_block(family); inst.mass = float(inst.asset.get("payload_mass_kg", inst.asset.get("mass_kg", inst.mass)))
    return inst
