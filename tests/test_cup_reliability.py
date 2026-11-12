"""cup-reliability round 1: stub-planner tests (no GPU) that run the REAL collector skill code (tools/datagen/
kin_dryrun.py kinematic world) with a fake planner whose joint vector is the TCP pose itself ([x, y, z, qw, qx, qy, qz]),
so a plan "reaches" exactly its goal. Reachability is scripted per test."""
import copy, json, math, sys, types
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/datagen"), str(ROOT / "tools/envs")]
import kin_dryrun as K
from crossbot.datagen import world as W, randomize, config, held_spheres as HS, multitable as MT
from crossbot.datagen.objects import asset_config


def yaw_of_quat_tool(q):
    """Horizontal tool-axis yaw of a side-grasp quaternion (tool z)."""
    R = K.CS.quat_to_R(q); z = R[:, 2]; return math.degrees(math.atan2(z[1], z[0]))


class FakePlanner:
    """q = [x, y, z, qw, qx, qy, qz]: fk is the identity. plan_* succeed (one-sample trajectory to the goal) unless the
    scripted predicates refuse; every call is logged."""
    def __init__(self, grasp_ok=lambda g: True, pose_ok=lambda goal, kw: True, way_ok=lambda wp, kw: True):
        self.grasp_ok, self.pose_ok, self.way_ok = grasp_ok, pose_ok, way_ok; self.calls = []

    @staticmethod
    def _q(pos, quat):
        return [float(v) for v in list(pos) + list(quat)]

    def fk(self, side, q):
        return {"pos": list(q[:3]), "quat": list(q[3:7])}

    def spheres(self, side, q):
        return []

    def attach_slots(self):
        return 32

    def plan_grasp(self, side, q_start, grasps, obstacles, other_spheres=None, approach=0.1, lift=0.1, lift_axis="z", lift_sign=-1.0):
        g = grasps[0]; ok = self.grasp_ok(g); self.calls.append(("plan_grasp", ok, g.get("yaw")))
        if not ok:
            return {"success": False, "status": "No grasp in goal set was reachable."}
        q = self._q(g["pos"], g["quat"]); ql = self._q(np.asarray(g["pos"]) + [0, 0, lift], g["quat"])
        return {"success": True, "approach": {"dt": 1 / 60, "q": [q]}, "grasp": {"dt": 1 / 60, "q": [q]}, "lift": {"dt": 1 / 60, "q": [ql]}}

    def plan_pose(self, side, q_start, goal, obstacles, **kw):
        ok = self.pose_ok(goal, kw); self.calls.append(("plan_pose", ok, goal, kw.get("attach") is not None))
        return {"success": ok, "status": None if ok else "none", "traj": {"dt": 1 / 60, "q": [self._q(goal["pos"], goal["quat"])]} if ok else None}

    def plan_waypoints(self, side, q_start, waypoints, obstacles, **kw):
        wp = waypoints[-1]; ok = self.way_ok(wp, kw); self.calls.append(("plan_waypoints", ok, wp, kw.get("attach")))
        out = {"success": ok, "status": None if ok else "none"}
        if ok:
            out["traj"] = {"dt": 1 / 60, "q": [self._q(wp["pos"], wp["quat"])]}
        return out


def world_for(variant, pl, sc, geo):
    cfg = config.load(); acfg = asset_config("D00864")
    ns = {"np": np, "math": math, "json": json, "time": __import__("time"), "traceback": __import__("traceback"), "W": W, "HS": HS, "FILL": __import__("crossbot.datagen.fill", fromlist=["x"]),
          "LIDM": __import__("crossbot.datagen.lid", fromlist=["x"]), "success": __import__("crossbot.datagen.success", fromlist=["x"]),
          "C": types.SimpleNamespace(GRIPPER_OPEN=0.0, GRIPPER_CLOSED=0.85), "cfg": cfg, "geo": geo, "pl": pl, "ACFG": acfg, "HELD_LAYOUT": HS.LAYOUT_32,
          "HELD_SLOTS": 32, "ENV_OFFSET": np.zeros(3), "a": types.SimpleNamespace(diagnostic="", lid_only=False, then_tray=False, fill=""), "MULTI": False, "HOME": np.array(K.HOME)}
    K.load_collector(ns)
    cup = sc["objects"][0]; lid = next((o for o in sc["objects"] if o.get("role") == "lid"), None)
    world = {cup["id"]: {"pos": list(cup["pos"]), "quat": W.yaw_quat(cup["yaw_deg"])}}
    if lid:
        world[lid["id"]] = {"pos": [lid["pos"][0], lid["pos"][1], lid["pos"][2] - 0.0933], "quat": W.yaw_quat(lid["yaw_deg"])}
    ns["T"] = K.FakeTask(world)
    job = types.SimpleNamespace(task="cup_place", variant=variant, index=0, split="dev")
    ep = K.KinEp(job, sc, world, pl, ns, cup["id"], lid["id"] if lid else None)
    ep.qs = {s: np.array(FakePlanner._q([0.0, 0.2, 1.3], [1, 0, 0, 0])) for s in ("left", "right")}
    return ns, ep, world


def scene(variant, seed=3):
    cfg = config.load(); geo = MT.table_geometry(-0.72, -0.036, 0.0); geo["stand"] = __import__("coffee_station").stand_pose(randomize.load_setup())
    S = randomize.SceneSampler(cfg, geo); job = next(j for j in config.jobs(cfg) if j.task == "cup_place" and j.variant == variant)
    sc = S.sample(job)
    assert "error" not in sc, sc.get("error")
    return sc, geo


def test_under_spout_spawn_v2_matches_the_reviewed_target():
    sc, geo = scene("spout_to_handover")
    spout = np.asarray(geo["machine"]["features"]["cup_place"][:2]); tgt = randomize.under_spout_target(geo, spout)
    p = np.asarray(sc["objects"][0]["pos"][:2])
    assert np.abs(p - tgt).max() <= randomize.UNDER_SPOUT_JITTER_M + 1e-9
    fy = math.radians(geo["machine"]["facing"]); md = np.array([math.cos(fy), math.sin(fy)])
    assert abs(float(np.dot(tgt - spout, md)) - 0.014) < 1e-9 and abs(float(np.linalg.norm(tgt - spout)) - math.hypot(0.014, 0.004)) < 1e-9
    src = (ROOT / "tools/datagen/collect.py").read_text()
    assert 'SPOUT_PROFILE = {"drop_m": 0.020, "away_m": 0.014, "lateral_away_from_wand_m": 0.004}' in src
    assert randomize.UNDER_SPOUT_TARGET == {"away_m": 0.014, "lateral_away_from_wand_m": 0.004}


def test_press_scenes_keep_the_v1_under_spout_spawn():
    cfg = config.load(); geo = MT.table_geometry(-0.72, -0.036, 0.0); geo["stand"] = __import__("coffee_station").stand_pose(randomize.load_setup())
    S = randomize.SceneSampler(cfg, geo); spout = np.asarray(geo["machine"]["features"]["cup_place"][:2])
    jobs = [j for j in config.jobs(cfg) if j.task == "press_button"]
    for j in jobs[:6]:
        sc = S.sample(j)
        for o in sc.get("objects", []):
            if o.get("role") == "target":
                assert np.abs(np.asarray(o["pos"][:2]) - spout).max() <= 0.008 + 1e-9


def test_lid_grasp_order_puts_the_closing_axis_across_the_cup_direction():
    cands = [{"yaw": math.radians(a)} for a in range(0, 360, 45)]
    out = K.load_collector({"np": np, "math": math})["lid_grasp_order"](cands, [0.0, 0.0], [0.12, 0.0])
    first = math.degrees(out[0]["yaw"]) % 180
    assert abs(first - 90) < 1e-6 and abs(math.degrees(out[-1]["yaw"]) % 180) < 1e-6


def test_table_to_spout_regrasps_at_a_reachable_yaw_and_inserts_along_the_slot_axis():
    sc, geo = scene("table_to_spout")
    reach = {}
    def grasp_ok(g):            # only yaws >= 50 deg away from the slot yaw are reachable (scripted)
        slot = reach.setdefault("slot", g["yaw"]); return abs(math.degrees(g["yaw"] - slot)) >= 50
    pl = FakePlanner(grasp_ok=grasp_ok); ns, ep, world = world_for("table_to_spout", pl, sc, geo)
    res = ns["run_to_spout"](ep)
    assert res["ok"], res.get("failure")
    assert abs(res["approach"]["regrasp_yaw_deg"]) >= 50
    slides = [c for c in pl.calls if c[0] == "plan_waypoints" and c[1] and c[3]]
    ins = slides[-1][2]       # last held waypoint = lower; its quat is the slot quat
    lower_yaw = yaw_of_quat_tool(ins["quat"]); assert abs(((lower_yaw - math.degrees(res["approach"]["tool_axis_xy"] and math.atan2(res["approach"]["tool_axis_xy"][1], res["approach"]["tool_axis_xy"][0]))) + 180) % 360 - 180) < 1.0
    passes = [t["regrasp"] for t in res["mix_tried"]]
    assert passes[0] == "slot yaw" and "re-yawed" in passes          # previous behaviour tried first


def test_table_to_spout_unchanged_when_the_slot_yaw_is_reachable():
    sc, geo = scene("table_to_spout")
    pl = FakePlanner(); ns, ep, world = world_for("table_to_spout", pl, sc, geo)
    res = ns["run_to_spout"](ep)
    assert res["ok"] and res["approach"]["regrasp_yaw_deg"] == 0.0 and len(res["mix_tried"]) == 1


def test_side_place_descend_uses_the_current_cup_pose_and_a_plannable_place_yaw():
    sc, geo = scene("handover_to_tray")
    goal = {"type": "place", "xy": sc["goal"]["xy"], "z_base": sc["goal"]["z_base"]}
    def pose_ok(g, kw):         # tray pre-pose reachable only with a tool re-yawed by >= 50 deg from the pick yaw
        if "pick" not in seen:
            return True
        return abs(((yaw_of_quat_tool(g["quat"]) - seen["pick"]) + 180) % 360 - 180) >= 50
    seen = {}
    def grasp_ok(g):
        seen["pick"] = math.degrees(g["yaw"]); return True
    pl = FakePlanner(grasp_ok=grasp_ok, pose_ok=pose_ok); ns, ep, world = world_for("handover_to_tray", pl, sc, geo)
    cup = sc["objects"][0]
    res = ns["run_side_place"](ep, cup, goal, sc["goal"].get("arm") or "right", lidded=True)
    assert res["ok"], res.get("failure")
    descends = [c for c in pl.calls if c[0] == "plan_waypoints" and c[1] and c[3] and c[3].get("support")]
    att = descends[-1][3]; box_xy = np.asarray(att["box"]["pos"][:2]); assert np.linalg.norm(box_xy - np.asarray(goal["xy"])) < 0.02   # model at the tray, not at the pick spot
    assert att["contact"]["kind"] == "place"


def test_lid_grasp_rejects_a_yaw_whose_held_lift_is_unplannable():
    sc, geo = scene("handover_to_tray")
    bad = {}
    def way_ok(wp, kw):
        a = kw.get("attach") or {}
        if a.get("support") and "table" in a["support"] and "first" not in bad:     # first lift precheck refused
            bad["first"] = True; return False
        return True
    pl = FakePlanner(way_ok=way_ok); ns, ep, world = world_for("handover_to_tray", pl, sc, geo)
    cup = sc["objects"][0]; side = sc["goal"].get("arm") or "right"
    res = ns["run_lid_close"](ep, cup, side)
    assert res.get("grasp_yaw_tried", 0) >= 2


def test_tray_collision_model_matches_the_authored_tray_and_supports_the_goal():
    sc, geo = scene("handover_to_tray")
    obs = W.fixture_obstacles(sc); names = [b["name"] for b in obs if b["name"].startswith("tray")]
    assert names == ["tray", "tray_rim_0", "tray_rim_1", "tray_rim_2", "tray_rim_3"]
    floor = obs[0]; assert abs(floor["pos"][2] + floor["dims"][2] / 2 - (sc["fixtures"]["tray"]["pos"][2] + randomize.TRAY_BASE_M)) < 1e-12
    assert W.TRAY_FLOOR_M == randomize.TRAY_BASE_M
    ns = K.load_collector({"np": np, "math": math})
    assert ns["support_under"](W.static_obstacles(geo) + obs, sc["goal"]["xy"], sc["goal"]["z_base"]) == ["tray"]
    rim_tops = {round(b["pos"][2] + b["dims"][2] / 2, 6) for b in obs[1:]}; assert rim_tops == {round(sc["fixtures"]["tray"]["pos"][2] + 0.018, 6)}
    src = (ROOT / "envs/tasks/coffee_station_task.py").read_text()
    assert "(L, W, 0.008)" in src and "0.012" in src            # authored floor 8 mm, rims 12 mm


def test_retrieval_replaces_the_reach_in_yaw_when_the_handover_needs_it():
    sc, geo = scene("spout_to_handover")
    seen = {}
    def grasp_ok(g):
        seen.setdefault("pick", math.degrees(g["yaw"])); return True
    def pose_ok(g, kw):        # handover pre-pose only reachable with the tool turned >= 50 deg from the reach-in yaw
        return "pick" not in seen or abs(((yaw_of_quat_tool(g["quat"]) - seen["pick"]) + 180) % 360 - 180) >= 50 or g["pos"][2] > 1.05 and False
    pl = FakePlanner(grasp_ok=grasp_ok, pose_ok=pose_ok); ns, ep, world = world_for("spout_to_handover", pl, sc, geo)
    res = ns["run_from_spout"](ep)
    assert res["ok"], res.get("failure")
    carries = [c for c in pl.calls if c[0] == "plan_pose" and c[1]]
    assert abs(((yaw_of_quat_tool(carries[-1][2]["quat"]) - seen["pick"]) + 180) % 360 - 180) >= 50
    fails = [c for c in pl.calls if c[0] == "plan_pose" and not c[1]]
    assert fails and abs(((yaw_of_quat_tool(fails[0][2]["quat"]) - seen["pick"]) + 180) % 360 - 180) < 1.0     # no re-yaw tried first


def test_open_cup_tray_variant_is_a_separate_task_and_runs_the_open_side_place():
    cfg = config.load(); js = config.jobs(cfg)
    from collections import Counter
    c = Counter(f"{j.task}/{j.variant}" for j in js)
    assert c["cup_place/handover_to_tray"] == 99 and c["cup_place/table_to_spout"] == 81 and c["cup_place_open/handover_to_tray_open"] == 60
    geo = MT.table_geometry(-0.72, -0.036, 0.0); geo["stand"] = __import__("coffee_station").stand_pose(randomize.load_setup())
    sc = randomize.SceneSampler(cfg, geo).sample(next(j for j in js if j.task == "cup_place_open"))
    assert not any(o.get("role") == "lid" for o in sc["objects"])
    pl = FakePlanner(); ns, ep, world = world_for("handover_to_tray_open", pl, sc, geo); ep.job.task = "cup_place_open"
    res = ns["run_expert"](ep)
    assert res["ok"], res.get("failure")
    att = [c_[3] for c_ in pl.calls if c_[0] == "plan_waypoints" and c_[1] and c_[3] and c_[3].get("support")][-1]
    assert att.get("spheres") and att["contact"]["kind"] == "place"          # open cup: profile spheres, not the lidded box
    src = (ROOT / "tools/datagen/collect.py").read_text()
    assert 'run_side_place(ep, _obj_now(ep, o0), tray_goal, b_arm, lidded=False)' in src


def test_single_station_deactivates_the_stray_machine_physics_scene_like_multitable():
    src = (ROOT / "tools/datagen/collect.py").read_text()
    i = src.index("T = CoffeeStationTask(stage); arms = T.build(geo)"); blk = src[i:i + 1400]
    assert "p.IsA(_UsdPhysics.Scene)" in blk and "_p.SetActive(False)" in blk and "RemoveAPI(_UsdPhysics.ArticulationRootAPI)" in blk
    assert '"machine_asset_fixes_single"' in src
