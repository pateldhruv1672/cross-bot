"""Generate the datacenter pack's priors (crossbot.priors/v1) and Nav2 occupancy map from envs/datacenter/layout.yaml.
No Isaac needed. Run: python envs/datacenter/tools/export_maps.py
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
RES = 0.05


def rack_ids(L):
    for row in L["racks"]["rows"]:
        for i in range(row["count"]):
            yield row, i, f"rack_{row['id']}{i + 1}"


def priors(L) -> dict:
    R, S = L["racks"], L["server"]
    E, F = [], []
    regions = {k: {"rect": v["rect"], "waypoints": [[(v["rect"][0] + v["rect"][2]) / 2, (v["rect"][1] + v["rect"][3]) / 2]], "label": v["label"]}
               for k, v in L["rooms"].items()}
    ca = L["cold_aisle"]
    regions[ca["id"]] = {"rect": ca["rect"], "waypoints": ca["waypoints"], "label": "cold aisle"}
    for h in L["hot_aisles"]:
        regions[h["id"]] = {"rect": h["rect"], "waypoints": [[(h["rect"][0] + h["rect"][2]) / 2, (h["rect"][1] + h["rect"][3]) / 2]], "label": h["id"].replace("_", " ")}
    d = L["door"]
    E.append({"id": d["id"], "type": "door", "label": "hall door", "pos": [d["wall_x"], d["centre_y"], 1.0], "approach": d["approach_workshop"],
              "attrs": {"open_force_n": d["open_force_n"], "open_mode": d["open_mode"], "hold_open": d["hold_open"], "width": d["width"]}})
    F.append([d["id"], "door_state", "closed"])
    for row, i, rid in rack_ids(L):
        x = row["x0"] + i * L["racks"]["pitch_x"]
        sgn = 1 if row["facing"] == "north" else -1
        fy = row["centre_y"] + sgn * R["size"][1] / 2
        E.append({"id": rid, "type": "rack", "label": f"rack {row['id'].upper()}{i + 1}", "pos": [x, row["centre_y"], R["size"][2] / 2],
                  "yaw_deg": 90.0 if sgn > 0 else -90.0, "attrs": {"units": R["units"], "model": "Vertiv VR3307", "front_y": fy}})
        for u in R["servers_at_u"]:
            z = R["u1_bottom_z"] + (u - 1) * R["u_height"] + S["size"][1] / 2
            slot, srv = f"{rid}_u{u}", f"srv_{row['id']}{i + 1}_u{u}"
            E.append({"id": slot, "type": "slot", "label": f"{rid.replace('_', ' ')} U{u}", "pos": [x, fy, round(z, 4)],
                      "approach": [x, round(fy + sgn * 0.55, 3), -90.0 * sgn], "attrs": {"rack": rid, "u": u, "kind": "rack_unit"}})
            F.append([slot, "part_of", rid])
            E.append({"id": srv, "type": "object", "label": f"server {row['id'].upper()}{i + 1} U{u}", "pos": [x, fy, round(z, 4)],
                      "attrs": {"mass_kg": S["mass_kg"], "min_grippers": S["min_grippers"], "model": S["model"], "kind": "server"}})
            F.append([srv, "inside", slot])
            for sl in S["dimm_slots"]:
                ds, dm = f"{srv}_dimm_{sl}", f"dimm_{row['id']}{i + 1}_u{u}_{sl}"
                E.append({"id": ds, "type": "slot", "label": f"{srv} DIMM {sl.upper()}", "pos": [x, fy, z], "parent": srv,
                          "offset": S["dimm_offsets"][sl], "attrs": {"enclosed": True, "kind": "dimm_socket"}})
                E.append({"id": dm, "type": "object", "label": f"memory module {sl.upper()} of {srv}", "pos": [x, fy, z],
                          "attrs": {"mass_kg": L["dimm"]["mass_kg"], "min_grippers": 1, "enclosed": True, "kind": "dimm"}})
                F.append([ds, "part_of", srv]); F.append([dm, "inside", ds]); F.append([dm, "health", "ok"])
            F.append([srv, "status", "ok"])
    b = L["bench"]
    top = b["top_height"]
    E.append({"id": b["id"], "type": "workstation", "label": "repair bench (xArm-7 station)", "pos": [b["pos"][0], b["pos"][1], top],
              "yaw_deg": b["yaw_deg"], "attrs": {"top_height": top, "size": b["size"]}})
    for k in ("mat", "spares_tray", "esd_bin"):
        m = b[k]
        p = [b["pos"][0] + m["offset"][0], b["pos"][1] + m["offset"][1], top]
        E.append({"id": m["id"], "type": "surface", "label": m["id"].replace("_", " "), "pos": p, "place_point": p,
                  "approach": m.get("approach"), "attrs": {}})
        F.append([m["id"], "part_of", b["id"]])
    pts = {b[k]["id"]: [b["pos"][0] + b[k]["offset"][0], b["pos"][1] + b[k]["offset"][1], top] for k in ("mat", "spares_tray", "esd_bin")}
    for s in L["spares"]:
        E.append({"id": s["id"], "type": "object", "label": "spare memory module", "pos": pts[s["rests_on"]],
                  "attrs": {"mass_kg": L["dimm"]["mass_kg"], "min_grippers": 1, "kind": "dimm"}})
        F.append([s["id"], "on", s["rests_on"]]); F.append([s["id"], "health", s["health"]])
    for dk in L["docks"]:
        E.append({"id": dk["id"], "type": "dock", "label": dk["id"].replace("_", " "), "pos": [dk["pose"][0], dk["pose"][1], 0.0],
                  "approach": dk["pose"], "attrs": {}})
    return {"schema": "crossbot.priors/v1", "frame": "map", "source": "layout", "entities": E, "facts": F, "regions": regions,
            "connections": [{"a": "workshop", "b": "data_hall", "via": d["id"]}]}


def occupancy(L):
    xs = [r["rect"] for r in L["rooms"].values()]
    x0, y0 = min(r[0] for r in xs) - 0.3, min(r[1] for r in xs) - 0.3
    x1, y1 = max(r[2] for r in xs) + 0.3, max(r[3] for r in xs) + 0.3
    W, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    occ = np.zeros((H, W), np.uint8)
    def fill(a, b, c, d, v=1):
        i0, i1 = int((a - x0) / RES), int(math.ceil((c - x0) / RES)); j0, j1 = int((b - y0) / RES), int(math.ceil((d - y0) / RES))
        occ[max(j0, 0):j1, max(i0, 0):i1] = v
    t = L["wall_thickness"]
    for r in xs:                                             # outer walls of every room
        fill(r[0] - t, r[1] - t, r[2] + t, r[1]); fill(r[0] - t, r[3], r[2] + t, r[3] + t)
        fill(r[0] - t, r[1] - t, r[0], r[3] + t); fill(r[2], r[1] - t, r[2] + t, r[3] + t)
    d = L["door"]
    fill(d["wall_x"] - 0.2, d["centre_y"] - d["width"] / 2, d["wall_x"] + 0.2, d["centre_y"] + d["width"] / 2, 0)
    R = L["racks"]
    for row, i, _ in rack_ids(L):
        x = row["x0"] + i * R["pitch_x"]
        fill(x - R["size"][0] / 2, row["centre_y"] - R["size"][1] / 2, x + R["size"][0] / 2, row["centre_y"] + R["size"][1] / 2)
    b = L["bench"]
    fill(b["pos"][0] - b["size"][0] / 2, b["pos"][1] - b["size"][1] / 2, b["pos"][0] + b["size"][0] / 2, b["pos"][1] + b["size"][1] / 2)
    for o in L["obstacles"]:
        fill(*o["rect"])
    img = np.where(occ[::-1] > 0, 0, 254).astype(np.uint8)       # map_server: row 0 = top (max y)
    return img, [round(x0, 3), round(y0, 3), 0.0]


def main(out_dir=None):
    L = yaml.safe_load(open(HERE / "layout.yaml"))
    out = Path(out_dir or HERE / "maps"); out.mkdir(parents=True, exist_ok=True)
    pri = priors(L)
    json.dump(pri, open(out / "datacenter_semantic.json", "w"), indent=1)
    img, origin = occupancy(L)
    with open(out / "datacenter.pgm", "wb") as f:
        f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode()); f.write(img.tobytes())
    yaml.safe_dump({"image": "datacenter.pgm", "mode": "trinary", "resolution": RES, "origin": origin, "negate": 0,
                    "occupied_thresh": 0.65, "free_thresh": 0.25}, open(out / "datacenter.yaml", "w"), sort_keys=False)
    print(f"{len(pri['entities'])} entities, {len(pri['facts'])} facts, map {img.shape[1]}x{img.shape[0]} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
