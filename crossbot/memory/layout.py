"""Authored map priors -> memory graph (source='layout').

Reads the coffee-lab semantic map (envs/coffee_lab/maps/coffee_lab_semantic.json, schema crossbot.coffee_lab.semantic/v1,
frame: map, metres) AT RUN TIME and writes it as prior knowledge: places with footprints, doors (connects, hardware,
approach poses), fixtures and spawn objects with layout pose priors. Every fact has source='layout', observer='layout'
and confidence < 1 (the file says the arrangement is a placeholder), so it is always distinguishable from robot
observations; a perception observation of the same entity replaces the layout prior (graph.ingest_observation).
People in the file are scenario spawns, not layout, and are NOT imported (where people are is perception's job).
Re-running is idempotent: unchanged facts are extended, changed ones superseded (valid_from = file mtime).
"""
from __future__ import annotations
import json, os
from typing import Any, Dict, List
from .graph import MemoryGraph
from . import spatial as S

LAYOUT_CONF = 0.6
# The map schema has no "leads to" field yet. Far side of each door: explicit `connects_to` if present, else inferred
# (recorded as inferred, lower confidence). Main entrance -> corridor comes from the user's photo of the lab door taken
# from the corridor (Mana uploads/files/eb5vqq9c9, 2026-11-11), not from the map file.
FAR_SIDE_RULES = [("corridor", "corridor", "label"), ("storage", "storage_room", "label"), ("fire exit", "outside", "label")]
FAR_SIDE_OVERRIDES = {"main_entrance": ("corridor", "user photo 2026-11-11 (lab entrance seen from the corridor)")}
FAR_SIDE_PLACES = {"corridor": ("corridor", ["hallway", "hall"]), "storage_room": ("storage room", ["storage"]),
                   "outside": ("outside the building", ["exterior", "fire escape"])}


def far_side(d: Dict[str, Any]):
    if d.get("connects_to"):
        return d["connects_to"], "map connects_to", LAYOUT_CONF
    if d["id"] in FAR_SIDE_OVERRIDES:
        tgt, why = FAR_SIDE_OVERRIDES[d["id"]]
        return tgt, why, 0.5
    lab = d.get("label", "").lower()
    for kw, tgt, how in FAR_SIDE_RULES:
        if kw in lab:
            return tgt, f"inferred from door {how} '{d.get('label')}'", 0.5
    return None, "unknown", 0.0


def _pose(g: MemoryGraph, eid: str, pos: List[float], t: float, z: float = 0.0, **kw):
    p = [float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else float(z)]
    g.set_layout_pose(eid, p, t, **kw)
    return p


def load_semantic_map(g: MemoryGraph, path: str) -> Dict[str, Any]:
    m = json.load(open(path))
    if not str(m.get("schema", "")).startswith("crossbot.coffee_lab.semantic/"):
        raise ValueError(f"unexpected map schema {m.get('schema')!r}")
    if not str(m.get("frame", "")).startswith("map"):
        raise S.FrameError(f"semantic map is not in the map frame: {m.get('frame')!r}")
    t = os.path.getmtime(path)
    src = {"source_file": os.path.relpath(path), "layout_status": m.get("layout_status", ""), "schema": m["schema"]}

    def fact(s, p, o, confidence=LAYOUT_CONF, **kw):
        """Idempotent for re-runs: an identical open layout fact is reused (non-functional predicates would duplicate)."""
        for f in g.facts_of(s, include_incoming=False, predicate=p):
            if f.valid_to is None and f.obj == o and f.source == "layout":
                return f
        return g.assert_fact(s, p, o, t, observer="layout", source="layout", confidence=confidence, **kw)
    W, H = m["room"]["size"]
    g.add_place("coffee_lab", "coffee lab", S.bbox_polygon(0, 0, W, H), [0.0, float(m["room"].get("wall_height", 2.7))],
                aliases=["lab", "room"], attrs=src, t=t)
    for rid, (x0, y0, x1, y1) in m.get("regions", {}).items():
        g.add_place(rid, rid.replace("_", " "), S.bbox_polygon(x0, y0, x1, y1), [0.0, 2.7], parent="coffee_lab", attrs=src, t=t)
    n_doors = 0
    for d in m.get("doors", []):
        cx, cy = d["centre"]
        g.add_entity(d["id"], "door", d.get("label", d["id"]).lower(), [d["id"].replace("_", " "), "door"],
                     {**src, **{k: d[k] for k in ("wall", "width", "height", "opens", "push_from", "pull_from", "swing_by_side", "leaves",
                                                  "approach_inside", "approach_outside", "access") if k in d}}, t)
        _pose(g, d["id"], [cx, cy, d.get("height", 2.1) / 2], t, extent=[d.get("width", 0.9), 0.05, d.get("height", 2.1)])
        fact(d["id"], "connects", "coffee_lab")
        tgt, why, conf = far_side(d)
        if tgt is not None:
            lab_, al = FAR_SIDE_PLACES.get(tgt, (tgt.replace("_", " "), []))
            g.add_entity(tgt, "place", lab_, al, {**src, "note": "beyond a lab door; no footprint in the map"}, t)
            fact(d["id"], "connects", tgt, confidence=conf, capability_context={"provenance": why})
        fact(d["id"], "locked", bool(d.get("locked", False)))
        acc = d.get("access") or {}
        if "card_reader" in acc:
            rid = d["id"] + "_card_reader"
            g.add_entity(rid, "fixture", "badge card reader", ["card reader", "badge reader"], {**src, **acc["card_reader"]}, t)
            _pose(g, rid, acc["card_reader"]["pos"], t)
            fact(rid, "part_of", d["id"])
        for side in ("lever_inside", "lever_outside"):
            if side in acc:
                hid = f"{d['id']}_{side}"
                g.add_entity(hid, "fixture", f"door lever ({side.split('_')[1]})", ["door handle", "lever handle"], {**src, **acc[side]}, t)
                _pose(g, hid, acc[side]["grip_centre"], t)
                fact(hid, "part_of", d["id"])
        n_doors += 1
    for tb in m.get("delivery_tables", []):
        g.add_entity(tb["id"], "fixture", tb["id"].replace("_", " "), ["table", "delivery table"],
                     {**src, **{k: tb[k] for k in ("tray_place", "robot_pose", "yaw_deg", "seats") if k in tb}}, t)
        _pose(g, tb["id"], [*tb["centre"], tb["top_height"]], t, extent=[*tb["size"], tb["top_height"]])
    for s in m.get("seats", []):
        g.add_entity(s["id"], "fixture", f"{s.get('type', 'seat')} {s['id'].split('_', 1)[-1].replace('_', ' ')}", ["seat", "chair"],
                     {**src, "table": s.get("table"), "facing_deg": s.get("facing_deg")}, t)
        _pose(g, s["id"], [*s["pos"], s.get("seat_height", 0.45)], t)
        if s.get("table"):
            fact(s["id"], "near", s["table"])
    k = m.get("kitchenette", {})
    if "counter" in k:
        c = k["counter"]; x0, x1 = c["x_range"]
        g.add_entity("counter", "fixture", "kitchenette counter", ["counter", "kitchen counter"], {**src, **c, "pose_note": "y centre assumed between front edge and wall"}, t)
        _pose(g, "counter", [(x0 + x1) / 2, (c["front_y"] + H) / 2, c["top_height"]], t, extent=[x1 - x0, H - c["front_y"], c["top_height"]])
    if "fridge" in k:
        g.add_entity("fridge", "fixture", "fridge", ["refrigerator"], src, t); _pose(g, "fridge", k["fridge"], t, z=0.9)
    xs = m.get("xarm_station")
    if xs:
        g.add_entity("xarm_station", "fixture", "xArm station table", ["xarm table", "robot arm station", "coffee robot"],
                     {**src, **{kk: xs[kk] for kk in ("yaw_deg", "arms", "cameras") if kk in xs}}, t)
        _pose(g, "xarm_station", [*xs["pos"], xs.get("table_top_height", 0.9)], t, extent=[*xs.get("table_size", [1.8, 0.9]), xs.get("table_top_height", 0.9)])
        be = xs.get("bird_eye_stand", {})
        if "camera" in be:
            g.add_entity("bird_eye_camera", "fixture", "bird-eye D435i camera", ["overhead camera"], {**src, "look_at": be.get("look_at"), "stand": be.get("model")}, t)
            _pose(g, "bird_eye_camera", be["camera"], t); fact("bird_eye_camera", "part_of", "xarm_station")
    cm = m.get("coffee_machine")
    if cm:
        g.add_entity("coffee_machine", "fixture", "coffee machine", ["espresso machine", "De'Longhi Magnifica"],
                     {**src, **{kk: cm[kk] for kk in ("model", "facing_deg", "spout", "cup_place", "buttons") if kk in cm}}, t)
        _pose(g, "coffee_machine", cm["pos"], t, extent=cm.get("dims_m"))
        fact("coffee_machine", "on", "xarm_station")
    tp = m.get("tray_pickup")
    if tp:
        g.add_entity("tray_pickup", "fixture", "tray pickup spot", ["tray pickup", "pickup point"], {**src, "robot_pose": tp.get("robot_pose")}, t)
        _pose(g, "tray_pickup", tp["tray_pos"], t)
    for cup in m.get("cups", []):
        g.add_entity(cup["id"], "object", cup["id"].replace("_", " "), ["mug", "cup"], {**src, "spawn": True}, t)
        _pose(g, cup["id"], cup["pos"], t)
    for dk in m.get("docks", []):
        g.add_entity(dk["id"], "fixture", f"{dk['robot']} dock", ["charging dock", "dock"], {**src, "robot": dk["robot"], "pose": dk["pose"]}, t)
        _pose(g, dk["id"], [dk["pose"][0], dk["pose"][1], 0.0], t)
    n_loc = 0
    for eid, est in list(g.poses.items()):        # located_in derived from layout coordinates
        if est.status != "layout" or eid in g.regions or g.entities[eid].type == "door":
            continue
        reg = S.region_for(est.position, {k: v for k, v in g.regions.items() if k != "coffee_lab"}) or "coffee_lab"
        if not g.place_chain(eid):            # an existing support relation (coffee machine on the station table) wins
            fact(eid, "located_in", reg, capability_context={"from_coordinates": True}); n_loc += 1
    return {"entities": len(g.entities), "facts": len(g.facts), "doors": n_doors, "regions": len(g.regions), "located_in": n_loc, "t": t}


DEMO_QUERY = """
MATCH (tp:Entity {ns:$ns, id:'tray_pickup'})
OPTIONAL MATCH (tp)-[:LOCATED_IN]->(area:Place)
WITH tp, area
MATCH (d:Door {ns:$ns})-[:CONNECTS]->(:Place {ns:$ns, id:'corridor'})
MATCH (cf:Fact {ns:$ns, predicate:'connects', obj_id:'corridor', subject:d.id})
RETURN tp.label AS tray_pickup, [round(tp.position.x, 3), round(tp.position.y, 3), round(tp.position.z, 3)] AS tray_xyz_m,
       area.id AS tray_area, d.id AS door, d.label AS door_label,
       [round(d.position.x, 3), round(d.position.y, 3), round(d.position.z, 3)] AS door_centre_xyz_m,
       round(point.distance(tp.position, d.position), 2) AS tray_to_door_m, cf.source AS source, cf.confidence AS confidence
ORDER BY tray_to_door_m
"""
