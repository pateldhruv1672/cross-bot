"""D00512 V1 grasp integration (candidate-unvalidated): pure tests, no Isaac/GPU."""
import json, math, sys, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/datagen"), str(ROOT / "tools/envs")]
from crossbot.datagen import objects as OBJ, held_spheres as HS, fill as FILL, config, randomize, multitable as MT
import test_cup_reliability as TCR


def test_d00512_native_asset_block_and_family_swap_keep_pose():
    b = OBJ.asset_block("d00512_cup", "full")
    assert b["native"] and b["id"] == "D00512" and b["body_subpath"] == "part_00" and b["usd"].endswith("D00512/simready_usd/D00512.usd")
    assert "candidate-unvalidated" in b["status"] and abs(b["payload_mass_kg"] - 0.397034547) < 1e-6
    o = {"id": "c", "family": "d00864_cup", "kind": "cup_asset", "role": "target", "pos": [0.1, 0.2, 0.9], "yaw_deg": 33.0,
         "asset": OBJ.asset_block("d00864_cup", "empty")}
    OBJ.set_family(o, "d00512_cup", "empty")
    assert o["pos"] == [0.1, 0.2, 0.9] and o["yaw_deg"] == 33.0 and o["asset"]["id"] == "D00512" and abs(o["mass"] - 0.224) < 1e-6
    assert abs(o["dims"]["h"] - 0.09805) < 1e-9 and o["grasp"]["width"] < OBJ.GRIPPER_MAX_OPEN_M


def test_d00512_profile_layout_has_no_coverage_loss_vs_d00864():
    c64 = OBJ.asset_config("D00864"); c5 = OBJ.asset_config("D00512")
    m64 = HS.cover_metrics(c64, HS.cup_spheres(c64, HS.LAYOUT_32)); L = HS.layout_for_asset(c5, 32)
    S = HS.cup_spheres(c5, L); m5 = HS.cover_metrics(c5, S)
    assert L is HS.LAYOUT_D00512_30 and len(S) == 30 <= 32
    assert m5["uncovered_max_m"] <= m64["uncovered_max_m"] and m5["over_top_m"] <= 0.0030 + 1e-9 and m5["over_bottom_m"] <= 0.0040 + 1e-9
    assert HS.layout_for_asset(c64, 32) is HS.LAYOUT_32
    # the measured profile is used (not the D00864 cone): radius at mid height from the ray-cast table
    assert abs(float(HS.outer_radius(c5, 0.05024)) - 0.02796) < 1e-5


def test_d00512_spill_limits_from_its_inner_profile():
    c5 = OBJ.asset_config("D00512")
    lim = FILL.spill_limits(c5, 1.0)
    assert lim["proxy_deg"] is not None and 15 < lim["proxy_deg"] < 25 and lim["plan_max_deg"] < lim["abort_deg"]


def test_set_pose_keeps_an_authored_quatf_orient():
    src = (ROOT / "envs/tasks/coffee_station_task.py").read_text()
    i = src.index("def _set_pose("); blk = src[i:i + 900]
    assert 'str(at.GetTypeName()) == "quatf"' in blk and "PrecisionFloat" in blk and "PrecisionDouble" in blk
    j = src.index("def _add_asset("); blk = src[j:j + 2200]
    assert 'a.get("native")' in blk and "MassAPI.Apply(body)" in blk and "CreatePrincipalAxesAttr" in blk


def _contact_log(pairs):
    K = TCR.K.load_collector({"np": np, "math": math})
    CL = K["ContactLog"]; c = object.__new__(CL); c.pairs = pairs; c.enabled = []
    return c


def test_contact_classification_flags_arm_collisions_but_not_grasp_support_or_mount():
    arms = {"left": "/World/xarm_left", "right": "/World/xarm_right"}; cup = "/World/Task/cup/part_00"
    r = {"steps": 1, "impulse_sum": 0.1, "max_step_impulse": 0.1}
    c = _contact_log({("hold", cup, "/World/xarm_left/left_finger"): r, ("settle_start", cup, "/World/Table"): r,
                      ("hold", cup, "/World/Table"): r, ("approach", "/World/Table", "/World/xarm_left/link_base"): r,
                      ("approach", "/World/Magnifica/body", "/World/xarm_left/link5"): r, ("lift", "/World/xarm_right/right_finger", "/World/Table"): r})
    kinds = {(row["phase"], row["b"] if row["a"] == cup else row["a"]): row["kind"] for row in c.classify(arms, cup, "left")}
    got = sorted(row["kind"] for row in c.classify(arms, cup, "left"))
    assert got == sorted(["grasp", "cup_support", "cup_support_during_hold", "mount", "UNEXPECTED", "UNEXPECTED"])


def test_grasp_v1_kinematic_flow_with_d00512():
    cfg = config.load(); geo = MT.table_geometry(-0.72, -0.036, 0.0); geo["stand"] = __import__("coffee_station").stand_pose(randomize.load_setup())
    js = config.jobs(cfg); sc = randomize.SceneSampler(cfg, geo).sample(next(j for j in js if j.task == "cup_place_open"))
    OBJ.set_family(sc["objects"][0], "d00512_cup", "full"); sc["goal"]["arm"] = "left"
    pl = TCR.FakePlanner(); ns, ep, world = TCR.world_for("handover_to_tray_open", pl, sc, geo)
    ns["a"].hold_s = 2.0; ns["a"].diagnostic = "grasp_v1"; ns["ACFG"] = OBJ.asset_config("D00512")
    res = ns["run_expert"](ep)
    assert res["ok"], res
    assert res["reset"]["xy_drift_mm"] <= 2.0 and abs(res["rise_mm"] - 50.0) < 1.0 and res["lower_planned"]
    held = [c_[3] for c_ in pl.calls if c_[0] == "plan_waypoints" and c_[3] and c_[3].get("support")]
    assert held and len(held[-1]["spheres"]) == 30 and held[-1]["contact"]["kind"] == "place"     # profile model, contact band set-down
