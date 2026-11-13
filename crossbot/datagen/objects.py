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


ASSET_SCALES = (0.75, 0.80, 0.85, 0.90)     # D00864 size variants (Dhruv 2026-11-12 13:48 PT); 1.00x = frozen reference


def scale_tag(scale: float) -> str:
    return f"s{int(round(float(scale) * 100)):03d}"


def asset_config(asset_id: str, scale: float = 1.0) -> Dict:
    """configs/assets/<id>.json: pinned source, licence, measured geometry and fill variants (tools/assets/*_derive.py).
    scale != 1: configs/assets/<id>_s<100*scale>.json, the uniformly scaled variant (tools/assets/d00864_derive.py --scale,
    tools/assets/d00864_scale_configs.py); only the D00864 sizes in ASSET_SCALES exist."""
    import json, os, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    name = asset_id.lower() if abs(float(scale) - 1.0) < 1e-9 else f"{asset_id.lower()}_{scale_tag(scale)}"
    p = root / "configs" / "assets" / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"no asset config for {asset_id} at scale {scale} ({p.name})")
    cfg = json.loads(p.read_text())
    cfg.setdefault("scale", 1.0); cfg["config_file"] = f"configs/assets/{p.name}"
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


def grasp_spec(kind: str, dims: Dict[str, float], cfg: Dict = None) -> Dict[str, float]:
    """Top-down grasp: fingers close across the narrowest horizontal width, pads at `z` above the base.
    cfg: scaled D00864 asset config (asset_config(id, scale)); None = the 1.00x numbers (unchanged)."""
    if kind == "lid_asset":
        # D00864 lid: grasp chosen by crossbot.datagen.lid.choose_lid_grasp (round 3: the dome, 7 deg collider taper, after
        # the cap collider fix; flange grasps v8-v13 were ejected from a 17-45 deg taper). z is the TCP height: the xArm TCP
        # is 10 mm beyond the fingertips; the band includes the 6.1 mm fingertip descent while closing on the dome.
        from crossbot.datagen.lid import choose_lid_grasp, lid_grasp_tcp_z
        lid = (cfg or {}).get("lid_grip")
        r = choose_lid_grasp(lid); k = r["choice"]
        return {"width": r["options"][k]["width_m"], "z": lid_grasp_tcp_z(0.0, k, lid), "approach": "top", "axis_yaw_free": 1.0, "grasp": k}
    if kind == "cup_asset":           # D00864: pads on the sleeve band (z 26-78 mm at 1.00x), measured cone + sleeve radius
        if cfg is None:
            z = 0.062; width = 2 * (0.09749 * z + 0.02705 + 0.00114)
        else:                         # same relative height on the (scaled) sleeve band, scaled measured profile
            c = cfg["cup"]; z = 0.062 * float(cfg.get("scale", 1.0)); width = 2 * (c["cone_k"] * z + c["cone_b"] + c["sleeve_thickness_m"])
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


ASSET_FAMILIES = {"d00864_cup": ("D00864", "cup"), "d00864_lid": ("D00864", "lid"),
                  "d00512_cup": ("D00512", "cup")}     # D00512: candidate-unvalidated native asset (cup alternatives), never pooled with D00864


def asset_block(family: str, fill: str = "empty", scale: float = 1.0) -> Dict:
    """Everything an episode needs to identify the asset instance exactly (id, revision, file, fill variant, payload,
    size variant + derived-file sha256 for scaled variants)."""
    aid, part = ASSET_FAMILIES[family]; cfg = asset_config(aid, scale)
    from pathlib import Path
    if "derived" not in cfg:          # NATIVE asset (D00512): referenced as-is; rigid body is a child prim; fill = payload on it
        usd = str(Path(cfg["cache_dir"]) / aid / "simready_usd" / f"{aid}.usd").replace("\\", "/")
        b = {"id": aid, "revision": cfg["revision"], "part": part, "usd": usd, "license": cfg["license"], "attribution": cfg["attribution"],
             "source_usd_sha256": cfg["source_usd_sha256"], "derive_tool": None, "native": True,
             "body_subpath": str(cfg["collider_rigid_body_prim"]).split(" ")[0], "fill_authoring": "mass_api_on_rigid_body",
             "status": cfg.get("status"), "scale": 1.0, "asset_config": cfg["config_file"], "frame_base_z": float(cfg.get("base_z_m", 0.0))}
        fv = cfg["fill_variants"]["empty" if fill == "dynamic" else fill]
        b.update({"fill": fill, "fillFraction": fv["fillFraction"], "liquid_volume_ml": fv["volume_ml"], "liquid_level_z_m": fv["level_z_m"],
                  "headspace_below_brim_m": fv["headspace_below_brim_m"], "payload_mass_kg": fv["payload_mass_kg"], "payload_com_m": fv["payload_com_m"],
                  "principal_inertia": fv["principal_inertia"], "principal_axes_wxyz": fv["principal_axes_wxyz"], "liquid_model": cfg["liquid_model"]})
        return b
    usd = str(Path(cfg["cache_dir"]) / cfg["derived"][part]).replace("\\", "/")
    b = {"id": aid, "revision": cfg["revision"], "part": part, "usd": usd, "license": cfg["license"], "attribution": cfg["attribution"],
         "source_usd_sha256": cfg["source_usd_sha256"], "derive_tool": cfg["derived"]["tool"],
         "scale": float(cfg.get("scale", 1.0)), "asset_config": cfg["config_file"]}
    if "outputs_sha256" in cfg["derived"]:
        b["derived_usd_sha256"] = cfg["derived"]["outputs_sha256"][Path(cfg["derived"][part]).name]
    if part == "cup":
        # "dynamic" = starts empty and fills during the brew (runtime payload + baked level meshes); numbers = empty
        fv = cfg["fill_variants"]["empty" if fill == "dynamic" else fill]
        b.update({"fill": fill, "fillFraction": fv["fillFraction"], "liquid_volume_ml": fv["volume_ml"], "liquid_level_z_m": fv["level_z_m"],
                  "headspace_below_brim_m": fv["headspace_below_brim_m"], "payload_mass_kg": fv["payload_mass_kg"], "payload_com_m": fv["payload_com_m"],
                  "principal_inertia": fv["principal_inertia"], "liquid_model": cfg["liquid_model"], "liquid_density_kg_m3": cfg["liquid_density_kg_m3"],
                  "frame_base_z": 0.0})
    else:
        b.update({"mass_kg": cfg["lid"]["mass_kg"], "frame_base_z": cfg["lid"]["flange_bottom_z_m"],
                  "radial_clearance_flange_to_bead_m": cfg["lid"].get("radial_clearance_flange_to_bead_m"),
                  "lid_model": "derived lid %s: flange slabs from measured radii + ceiling slab + dome hull; 32-sphere held model %s" % (
                      cfg.get("scale_tag", "1.00x"), "scaled LID_LAYOUT" if abs(float(cfg.get("scale", 1.0)) - 1) > 1e-9 else "LID_LAYOUT")})
    return b


def set_fill(o: Dict, fill: str) -> Dict:
    """Switch an asset cup's fill variant (scene dict); mass follows the variant's payload. Keeps the size variant."""
    o["asset"] = asset_block(o["family"], fill, (o.get("asset") or {}).get("scale", 1.0)); o["mass"] = o["asset"]["payload_mass_kg"]; return o


def set_family(o: Dict, family: str, fill: str = None) -> Dict:
    """Swap a scene cup (dict) to another pinned cup asset family (e.g. d00512_cup), keeping position (base on its support)
    and yaw: asset block, measured dims, mass and a generic side/top grasp spec come from that asset's config."""
    aid, part = ASSET_FAMILIES[family]; cfg = asset_config(aid)
    fill = fill or (o.get("asset") or {}).get("fill", "empty")
    o["family"] = family; o["kind"] = "cup"; c = cfg["cup"]
    o["dims"] = {"top_d": c["top_d"], "bottom_d": c["bottom_d"], "h": c["h"]}
    o["asset"] = asset_block(family, fill); o["mass"] = o["asset"]["payload_mass_kg"]
    o["grasp"] = grasp_spec("cup", o["dims"])
    return o


def set_scale(o: Dict, scale: float) -> Dict:
    """Switch a D00864 cup or lid (scene dict) to a size variant: asset block, measured dims, grasp spec and mass all come
    from the scaled config. Position (base on its support) and yaw are kept, so matched seeds stay matched across sizes."""
    if o.get("family") not in ASSET_FAMILIES:
        return o
    aid, part = ASSET_FAMILIES[o["family"]]; cfg = asset_config(aid, scale)
    fill = (o.get("asset") or {}).get("fill", "empty")
    o["asset"] = asset_block(o["family"], fill, scale) if part == "cup" else asset_block(o["family"], "empty", scale)
    if part == "cup":
        c = cfg["cup"]; o["dims"] = {"top_d": c["top_d"], "bottom_d": c["bottom_d"], "h": c["h"]}; o["mass"] = o["asset"]["payload_mass_kg"]
    else:
        L = cfg["lid"]; o["dims"] = {"top_d": L["outer_d"], "bottom_d": L["outer_d"], "h": L["top_z_m"] - L["flange_bottom_z_m"]}; o["mass"] = L["mass_kg"]
    o["grasp"] = grasp_spec(o["kind"], o["dims"], cfg if abs(float(scale) - 1.0) > 1e-9 else None)
    return o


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
