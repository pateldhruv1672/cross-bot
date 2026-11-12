"""Export the coffee lab's 2D occupancy map (Nav2 map_server PGM + YAML) and semantic locations (JSON).

Both come from envs/coffee_lab/layout.yaml through coffee_layout.py, the same geometry the USD builder uses.
    python tools/envs/export_maps.py [--out envs/coffee_lab/maps]
Writes coffee_lab.pgm, coffee_lab.yaml (resolution 0.05 m, trinary) and coffee_lab_semantic.json.
Static map content: walls, door frames, LOCKED door panels, and every static prop that occupies the
map.obstacle_z height band (footprint = rotated bounding box, conservative). Unlocked doorways are free.
People, robots and movable objects (cups, tray, kettle) are not in the static map.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coffee_layout as cl

FREE, OCC, UNKNOWN = 254, 0, 205


def _poly_mask(xs, ys, corners):
    """Boolean mask of points inside a convex polygon (counter-clockwise or clockwise)."""
    inside = np.ones(xs.shape, bool)
    c = np.asarray(corners)
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    s = 1.0 if area > 0 else -1.0
    for i in range(len(c)):
        x0, y0 = c[i]
        x1, y1 = c[(i + 1) % len(c)]
        inside &= s * ((x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)) >= -1e-9
    return inside


def _box_corners(cx, cy, sx, sy):
    return np.array([[cx - sx / 2, cy - sy / 2], [cx + sx / 2, cy - sy / 2], [cx + sx / 2, cy + sy / 2], [cx - sx / 2, cy + sy / 2]])


def obstacle_polygons(lay):
    t = lay["room"]["wall_thickness"]
    fw = lay["door_physics"]["frame_width"]
    polys = []
    for w in cl.wall_boxes(lay):
        cx, cy, cz, sx, sy, sz = w["box"]
        if cz - sz / 2 <= lay["map"]["obstacle_z"][0] + 1e-6:      # full-height pieces only (headers are above robots)
            polys.append(("wall_" + w["wall"], _box_corners(cx, cy, sx, sy)))
    for d in lay["doors"]:
        g = cl.door_geometry(lay, d)
        a, n = g["along"], g["normal_in"]
        for side in (-1, 1):   # jambs
            c = g["centre"] + a * side * (d["width"] / 2 + fw / 2) - n * t / 2
            polys.append((f"{d['id']}_jamb", _box_corners(c[0], c[1], abs(a[0]) * fw + abs(n[0]) * t, abs(a[1]) * fw + abs(n[1]) * t)))
        if d["locked"]:   # a locked, closed door blocks the whole opening through the wall thickness
            c = g["centre"] - n * t / 2
            polys.append((f"{d['id']}_panel", _box_corners(c[0], c[1], abs(a[0]) * d["width"] + abs(n[0]) * t, abs(a[1]) * d["width"] + abs(n[1]) * t)))
    for o in cl.obstacle_footprints(lay):
        polys.append((o["id"], o["corners"]))
    return polys


def rasterize(lay, supersample=3):
    W, L = lay["room"]["size"]
    t = lay["room"]["wall_thickness"]
    res, margin = lay["map"]["resolution"], lay["map"]["margin"]
    x0, y0 = -t - margin, -t - margin
    nx = int(math.ceil((W + 2 * (t + margin)) / res))
    ny = int(math.ceil((L + 2 * (t + margin)) / res))
    k = supersample
    sub = (np.arange(k) + 0.5) / k * res
    xs = x0 + (np.arange(nx)[:, None] * res + sub[None, :]).reshape(-1)
    ys = y0 + (np.arange(ny)[:, None] * res + sub[None, :]).reshape(-1)
    X, Y = np.meshgrid(xs, ys)                    # (ny*k, nx*k)
    occ = np.zeros(X.shape, bool)
    for _, poly in obstacle_polygons(lay):
        mn, mx = poly.min(0), poly.max(0)
        ix = (xs >= mn[0] - res) & (xs <= mx[0] + res)
        iy = (ys >= mn[1] - res) & (ys <= mx[1] + res)
        if not ix.any() or not iy.any():
            continue
        sl = np.ix_(iy, ix)
        occ[sl] |= _poly_mask(X[sl], Y[sl], poly)
    occ_c = occ.reshape(ny, k, nx, k).any(axis=(1, 3))
    inside = ((X >= 0) & (X <= W) & (Y >= 0) & (Y <= L)).reshape(ny, k, nx, k).mean(axis=(1, 3)) >= 0.5
    # doorways (unlocked) are free through the wall thickness
    door_free = np.zeros(X.shape, bool)
    if lay["map"].get("unlocked_doors", "free") == "free":
        for d in lay["doors"]:
            if d["locked"]:
                continue
            g = cl.door_geometry(lay, d)
            a, n = g["along"], g["normal_in"]
            c = g["centre"] - n * t / 2
            poly = _box_corners(c[0], c[1], abs(a[0]) * d["width"] + abs(n[0]) * (t + 2 * res), abs(a[1]) * d["width"] + abs(n[1]) * (t + 2 * res))
            door_free |= _poly_mask(X, Y, poly)
    door_c = door_free.reshape(ny, k, nx, k).mean(axis=(1, 3)) >= 0.5
    grid = np.full((ny, nx), UNKNOWN, np.uint8)
    grid[inside | door_c] = FREE
    grid[occ_c] = OCC
    grid[door_c & ~occ_c] = FREE
    return grid, (x0, y0), res


def write_pgm(path, grid):
    img = np.flipud(grid)   # PGM row 0 is the top (max y); Nav2 origin is the bottom-left cell
    with open(path, "wb") as f:
        f.write(f"P5\n# coffee_lab occupancy (tools/envs/export_maps.py)\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        f.write(img.tobytes())


def read_pgm(path):
    data = Path(path).read_bytes()
    parts, i = [], 0
    while len(parts) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        parts.append(data[i:j])
        i = j
    w, h = int(parts[1]), int(parts[2])
    return np.flipud(np.frombuffer(data[i + 1:i + 1 + w * h], np.uint8).reshape(h, w))


def semantic(lay, origin, res, shape):
    r3 = lambda v: [round(float(x), 3) for x in v]
    doors = []
    for d in lay["doors"]:
        g = cl.door_geometry(lay, d)
        doors.append({
            "id": d["id"], "label": d.get("label", d["id"]), "wall": d["wall"], "centre": r3(g["centre"]), "width": d["width"],
            "height": d["height"], "hinge": r3(g["hinge"]), "opens": "into the lab" if d["swing"] == "in" else "into the corridor",
            "push_from": g["push_from"], "pull_from": g["pull_from"], "locked": bool(d["locked"]),
            "hinge_limits_deg": list(g["limits_deg"]),
            "approach_inside": r3(list(g["approach_inside"]) + [math.degrees(math.atan2(-g["normal_in"][1], -g["normal_in"][0]))]),
            "approach_outside": r3(list(g["approach_outside"]) + [math.degrees(math.atan2(g["normal_in"][1], g["normal_in"][0]))]),
        })
    props = {p["id"]: p for p in cl.all_props(lay)}
    items = cl.station_items_world(lay)
    by_sem = {}
    for it in items:
        by_sem.setdefault(it.get("semantic"), []).append(it)
    cabinets = [p for p in props.values() if p.get("semantic") == "counter"]
    xs = [c["pos"][0] for c in cabinets]
    cab = lay["assets"]["base_cabinet"]["dims"]
    st_p, st_yaw = cl.station_pose(lay)
    setup = cl.station_setup(lay)
    serving = lay["xarm_station"]["serving"]
    tables = []
    for p in props.values():
        if p.get("semantic") != "delivery_table":
            continue
        a = lay["assets"][p["asset"]]
        dv = next((d for d in lay["deliveries"] if d["table"] == p["id"]), None)
        tables.append({"id": p["id"], "centre": r3(p["pos"][:2]), "top_height": a["dims"][2], "size": a["dims"][:2], "yaw_deg": p["asset_yaw"],
                       "seats": [s["id"] for s in cl.seats(lay) if s["table"] == p["id"]],
                       "tray_place": r3(list(dv["tray_place"]) + [a["dims"][2]]) if dv else None,
                       "robot_pose": r3(dv["robot_pose"]) if dv else None})
    people = []
    for pp in lay.get("people", []):
        if pp.get("seat"):
            s = props[pp["seat"]]
            people.append({"id": pp["id"], "pose": pp["pose"], "seat": pp["seat"], "table": s.get("table"), "pos": r3(s["pos"][:2])})
        else:
            people.append({"id": pp["id"], "pose": pp["pose"], "pos": r3(pp["pos"]), "facing_deg": pp.get("facing", 0)})
    return {
        "schema": "crossbot.coffee_lab.semantic/v1",
        "frame": "map: origin at the south-west interior corner on the floor, +x east, +y north, z up; metres, yaw deg CCW from +x",
        "layout_status": "placeholder arrangement; only the 22 x 42 ft footprint and the scenario come from the user",
        "room": {"size": lay["room"]["size"], "wall_height": lay["room"]["wall_height"]},
        "map": {"image": "coffee_lab.pgm", "resolution": res, "origin": [round(origin[0], 3), round(origin[1], 3), 0.0], "size_cells": [shape[1], shape[0]]},
        "doors": doors,
        "seats": cl.seats(lay),
        "delivery_tables": tables,
        "kitchenette": {"region": lay["regions"]["kitchenette"],
                        "counter": {"x_range": [round(min(xs) - cab[0] / 2, 3), round(max(xs) + cab[0] / 2, 3)],
                                    "front_y": round(cabinets[0]["pos"][1] - cab[1] / 2, 3), "top_height": cab[2]},
                        "fridge": r3(props["fridge"]["pos"][:2])},
        "xarm_station": {"pos": r3(st_p), "yaw_deg": st_yaw, "table_top_height": setup["table"]["top_height"],
                         "table_size": setup["table"]["size"][:2], "arms": ["left", "right"], "cameras": list(setup["cameras"].keys())},
        "coffee_machine": {"pos": r3(by_sem["coffee_machine"][0]["pos"]), "facing_deg": by_sem["coffee_machine"][0]["facing"],
                           "cup_fill_pos": r3(list(st_p + cl.yaw_rot(st_yaw) @ np.array(serving["cup_fill_pos"])) + [setup["table"]["top_height"]])},
        "cups": [{"id": c["id"], "pos": r3(c["pos"])} for c in by_sem.get("cup", [])],
        "tray_pickup": {"tray_pos": r3(by_sem["tray"][0]["pos"]), "robot_pose": r3(serving["tray_pickup_robot_pose"])},
        "people": people,
        "docks": [{"id": d["id"], "robot": d["robot"], "pose": r3(list(d["pos"]) + [d["facing"]])} for d in lay["docks"]],
        "spawns": {name: next(r3(list(d["pos"]) + [d["facing"]]) for d in lay["docks"] if d["id"] == r["dock"]) for name, r in lay["robots"].items()},
        "regions": lay["regions"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default=str(cl.LAYOUT))
    ap.add_argument("--out", default=str(cl.ENV_DIR / "maps"))
    a = ap.parse_args()
    lay = cl.load(a.layout)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grid, origin, res = rasterize(lay)
    write_pgm(out / "coffee_lab.pgm", grid)
    (out / "coffee_lab.yaml").write_text(
        "image: coffee_lab.pgm\nmode: trinary\n"
        f"resolution: {res}\norigin: [{origin[0]:.3f}, {origin[1]:.3f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n", encoding="utf-8")
    sem = semantic(lay, origin, res, grid.shape)
    (out / "coffee_lab_semantic.json").write_text(json.dumps(sem, indent=1) + "\n", encoding="utf-8")
    n = grid.size
    print(f"map {grid.shape[1]}x{grid.shape[0]} cells at {res} m: free {np.mean(grid == FREE):.1%}, occupied {np.mean(grid == OCC):.1%}, unknown {np.mean(grid == UNKNOWN):.1%}")
    print(f"semantic: {len(sem['doors'])} doors, {len(sem['seats'])} seats, {len(sem['delivery_tables'])} delivery tables, {len(sem['docks'])} docks")


if __name__ == "__main__":
    main()
