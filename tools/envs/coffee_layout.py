"""Coffee-lab layout geometry: one place that turns envs/coffee_lab/layout.yaml into world-frame geometry.

Pure Python (numpy + PyYAML). Used by the USD builder (build_coffee_lab.py), the occupancy/semantic exporter
(export_maps.py) and the tests, so the simulated lab, the Nav2 map and the agents' semantic memory cannot drift apart.
Frame: origin at the south-west interior corner on the floor, +x east (22 ft wall), +y north (42 ft wall), +z up.
"""
import json, math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = ROOT / "envs" / "coffee_lab"
LAYOUT = ENV_DIR / "layout.yaml"

WALLS = {   # along-wall unit vector, inward normal, interior face coordinate (filled in from the room size)
    "south": {"along": (1.0, 0.0), "normal": (0.0, 1.0)},
    "north": {"along": (1.0, 0.0), "normal": (0.0, -1.0)},
    "west": {"along": (0.0, 1.0), "normal": (1.0, 0.0)},
    "east": {"along": (0.0, 1.0), "normal": (-1.0, 0.0)},
}
LOW_END = {"south": "west", "north": "west", "west": "south", "east": "south"}   # hinge name at the low-coordinate jamb


def load(path=LAYOUT):
    lay = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate(lay)
    return lay


def validate(lay):
    W, L = lay["room"]["size"]
    ids = set()
    for group in ("props", "doors", "people", "docks"):
        for it in lay.get(group, []):
            if it["id"] in ids:
                raise ValueError(f"duplicate id {it['id']}")
            ids.add(it["id"])
    for it in lay["xarm_station"]["items"]:
        if it["id"] in ids:
            raise ValueError(f"duplicate id {it['id']}")
        ids.add(it["id"])
    for p in lay["props"] + lay["xarm_station"]["items"]:
        if p["asset"] not in lay["assets"]:
            raise ValueError(f"{p['id']}: unknown asset {p['asset']}")
    for d in lay["doors"]:
        if d["wall"] not in WALLS:
            raise ValueError(f"{d['id']}: wall must be one of {list(WALLS)}")
        if d["swing"] not in ("in", "out"):
            raise ValueError(f"{d['id']}: swing must be in|out")
        lo = LOW_END[d["wall"]]
        hi = {"west": "east", "south": "north"}[lo]
        if is_double(d):
            if d.get("active_leaf") not in (lo, hi):
                raise ValueError(f"{d['id']}: active_leaf on a {d['wall']} wall must be {lo} or {hi}")
        elif d["hinge"] not in (lo, hi):
            raise ValueError(f"{d['id']}: hinge on a {d['wall']} wall must be {lo} or {hi}")
        span = W if d["wall"] in ("south", "north") else L
        fw = lay["door_physics"]["frame_width"]
        if not (door_width(d) / 2 + fw <= d["offset"] <= span - door_width(d) / 2 - fw):
            raise ValueError(f"{d['id']}: door does not fit on the {d['wall']} wall")
    people_seats = [p["seat"] for p in lay.get("people", []) if p.get("seat")]
    props = {p["id"]: p for p in lay["props"]}
    for s in people_seats:
        if s not in props or props[s].get("semantic") != "seat":
            raise ValueError(f"person seat {s} is not a seat prop")
    return True


def yaw_rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def wall_face(lay, wall):
    """Interior face position of a wall: (coordinate axis index, value)."""
    W, L = lay["room"]["size"]
    return {"south": (1, 0.0), "north": (1, L), "west": (0, 0.0), "east": (0, W)}[wall]


def is_double(d):
    return d.get("leaves", "single") == "double"


def door_width(d):
    """Clear width of the whole doorway (both leaves for a double door)."""
    return 2 * float(d["leaf_width"]) if is_double(d) else float(d["width"])


def _leaf(lay, d, centre, a, n, low, name, active, width):
    t = lay["room"]["wall_thickness"]
    hinge_along = centre - a * width if low else centre + a * width
    if not is_double(d):
        hinge_along = centre - a * width / 2 if low else centre + a * width / 2
    latch_dir = a if low else -a
    swing_dir = n if d["swing"] == "in" else -n
    # Hinge axis on the face the door swings towards (interior face for swing-in, exterior face for swing-out).
    hinge = hinge_along if d["swing"] == "in" else hinge_along - n * t
    sign = float(np.sign(latch_dir[0] * swing_dir[1] - latch_dir[1] * swing_dir[0]))   # (z x latch) . swing
    locked = bool(d["locked"]) or not active
    lo, hi = (0.0, sign * d["max_open_deg"]) if not locked else (0.0, 0.0)
    return {"name": name, "active": bool(active), "width": float(width), "hinge": hinge, "latch_dir": latch_dir,
            "yaw_deg": math.degrees(math.atan2(latch_dir[1], latch_dir[0])), "open_sign": sign,
            "limits_deg": (min(lo, hi), max(lo, hi)), "locked": locked}


def door_geometry(lay, d):
    """World geometry of one door (single or double). All points at floor level (z = 0).
    Top-level hinge/latch/limits describe the active leaf (the only leaf of a single door)."""
    t = lay["room"]["wall_thickness"]
    a = np.array(WALLS[d["wall"]]["along"])
    n = np.array(WALLS[d["wall"]]["normal"])
    axis, face = wall_face(lay, d["wall"])
    centre = np.zeros(2)
    centre[axis] = face
    centre[1 - axis] = d["offset"]
    lo_name = LOW_END[d["wall"]]
    hi_name = {"west": "east", "south": "north"}[lo_name]
    if is_double(d):
        lw = float(d["leaf_width"])
        leaves = [_leaf(lay, d, centre, a, n, True, lo_name, d["active_leaf"] == lo_name, lw),
                  _leaf(lay, d, centre, a, n, False, hi_name, d["active_leaf"] == hi_name, lw)]
    else:
        low = d["hinge"] == lo_name
        leaves = [_leaf(lay, d, centre, a, n, low, lo_name if low else hi_name, True, float(d["width"]))]
    act = next(lf for lf in leaves if lf["active"])
    swing_dir = n if d["swing"] == "in" else -n
    act_centre = act["hinge"] + act["latch_dir"] * act["width"] / 2
    act_centre = act_centre + n * (t if d["swing"] == "out" else 0.0)       # back on the interior wall face
    return {
        "centre": centre, "along": a, "normal_in": n, "swing_dir": swing_dir, "leaves": leaves, "width": door_width(d),
        "hinge": act["hinge"], "latch_dir": act["latch_dir"], "yaw_deg": act["yaw_deg"], "open_sign": act["open_sign"],
        "limits_deg": act["limits_deg"],
        "push_from": "outside" if d["swing"] == "in" else "inside",
        "pull_from": "inside" if d["swing"] == "in" else "outside",
        "active_centre": act_centre,
        "approach_inside": act_centre + n * 0.9, "approach_outside": act_centre - n * (t + 0.9),
    }


def wall_boxes(lay):
    """Wall segments as boxes (cx, cy, cz, sx, sy, sz), leaving rough openings for doors and adding headers."""
    W, L = lay["room"]["size"]
    t, H = lay["room"]["wall_thickness"], lay["room"]["wall_height"]
    fw = lay["door_physics"]["frame_width"]
    out = []
    spans = {"south": (-t, W + t), "north": (-t, W + t), "west": (0.0, L), "east": (0.0, L)}
    for wall, (s0, s1) in spans.items():
        axis, face = wall_face(lay, wall)
        n = np.array(WALLS[wall]["normal"])
        mid = face - n[axis] * t / 2            # wall centre line (outside the interior face)
        openings = sorted((d["offset"] - door_width(d) / 2 - fw, d["offset"] + door_width(d) / 2 + fw, d["height"] + fw)
                          for d in lay["doors"] if d["wall"] == wall)
        cur = s0
        pieces = []
        for o0, o1, top in openings:
            if o0 > cur:
                pieces.append((cur, o0, 0.0, H))
            pieces.append((o0, o1, top, H))       # header above the door
            cur = o1
        if cur < s1:
            pieces.append((cur, s1, 0.0, H))
        for p0, p1, z0, z1 in pieces:
            if p1 - p0 < 1e-6 or z1 - z0 < 1e-6:
                continue
            c_al, s_al = (p0 + p1) / 2, p1 - p0
            if axis == 1:   # south/north: along x
                out.append({"wall": wall, "box": (c_al, mid, (z0 + z1) / 2, s_al, t, z1 - z0)})
            else:
                out.append({"wall": wall, "box": (mid, c_al, (z0 + z1) / 2, t, s_al, z1 - z0)})
    return out


def station_pose(lay):
    st = lay["xarm_station"]
    return np.array(st["pos"], float), float(st.get("yaw", 0.0))


def station_setup(lay):
    return json.loads((ROOT / lay["xarm_station"]["setup"]).read_text(encoding="utf-8"))


def station_items_world(lay):
    """xArm-station items in world coordinates (z = station table top)."""
    p, yaw = station_pose(lay)
    top = station_setup(lay)["table"]["top_height"]
    R = yaw_rot(yaw)
    out = []
    for it in lay["xarm_station"]["items"]:
        w = p + R @ np.array(it["pos"], float)
        out.append({**it, "pos": [float(w[0]), float(w[1]), float(top)], "facing": float(it.get("facing", 0.0)) + yaw})
    return out


def station_table_footprint(lay):
    p, yaw = station_pose(lay)
    t = station_setup(lay)["table"]
    return {"id": "xarm_table", "centre": p, "dims": (t["size"][0], t["size"][1]), "yaw": yaw, "z": (0.0, t["top_height"])}


def all_props(lay):
    """Room props plus xArm-station items, each with world pos [x, y, z] and asset yaw (deg)."""
    out = []
    for p in lay["props"]:
        out.append({**p, "pos": [float(v) for v in (list(p["pos"]) + [0.0])[:3]]})
    out += station_items_world(lay)
    for p in out:
        a = lay["assets"][p["asset"]]
        p["asset_yaw"] = float(p.get("facing", 0.0)) - float(a.get("front_yaw", 0.0))
    return out


def footprint_corners(centre, dims, yaw_deg):
    hx, hy = dims[0] / 2, dims[1] / 2
    c = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    return c @ yaw_rot(yaw_deg).T + np.asarray(centre, float)[:2]


def obstacle_footprints(lay):
    """Static obstacles projected to the floor: props intersecting the map height band and the xArm table."""
    z0, z1 = lay["map"]["obstacle_z"]
    out = []
    for p in all_props(lay):
        a = lay["assets"][p["asset"]]
        bz0 = p["pos"][2]
        bz1 = bz0 + a["dims"][2]
        if p.get("physics") == "dynamic":     # cups, tray, kettle: movable, not part of the static map
            continue
        if bz1 < z0 or bz0 > z1:
            continue
        out.append({"id": p["id"], "corners": footprint_corners(p["pos"], a["dims"], p["asset_yaw"])})
    ft = station_table_footprint(lay)
    out.append({"id": ft["id"], "corners": footprint_corners(ft["centre"], ft["dims"], ft["yaw"])})
    return out


def seats(lay):
    props = {p["id"]: p for p in all_props(lay)}
    occ = {pp["seat"]: pp["id"] for pp in lay.get("people", []) if pp.get("seat")}
    out = []
    for pid, p in props.items():
        if p.get("semantic") != "seat":
            continue
        a = lay["assets"][p["asset"]]
        out.append({"id": pid, "type": p["asset"], "table": p.get("table"), "pos": [round(v, 3) for v in p["pos"][:2]],
                    "seat_height": a.get("seat_height", 0.45), "facing_deg": p.get("facing", 0.0),
                    "occupied_by": occ.get(pid)})
    return out
