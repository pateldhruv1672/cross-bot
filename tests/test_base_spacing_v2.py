"""Base-spacing ablation v2 (0.90/0.95/1.00/1.05 m total gap): pre-registered config, symmetric outward variants,
materialized setups, offline checks and the xArm-7 kinematic proxy. Pure python; no simulator, no planner."""
import copy, json, math
from pathlib import Path
import numpy as np
import pytest

from crossbot.experiments import base_spacing as B, xarm7_kin as K

ROOT = Path(__file__).resolve().parents[1]
SETUP = json.loads((ROOT / "setup.json").read_text())
CFG = B.load_config(B.CONFIG_V2)


def test_v2_config_registered_levels_cap_and_v1_untouched():
    iv = CFG["independent_variable"]
    assert iv["levels"] == [0.90, 0.95, 1.00, 1.05] and iv["baseline_m"] == 0.90 and iv["max_allowed_m"] == 1.05
    assert "decisionApprovals/2026-11-12-1806" in iv["approval"]["source"] and iv["approval"]["scope"] == "simulation-only"
    v1 = B.load_config()                                              # v1 keeps its own 1.0 m cap
    assert v1["independent_variable"]["max_allowed"] == 1.0 and v1["id"] == "base_spacing_v1"
    with pytest.raises(ValueError):
        B.variant_setup(SETUP, 1.05)                                  # v1 default cap still refuses 1.05


@pytest.mark.parametrize("gap,shift", [(0.90, 0.0), (0.95, 0.025), (1.00, 0.05), (1.05, 0.075)])
def test_variant_from_gap_symmetric_outward(gap, shift):
    v = B.variant_from_gap(SETUP, gap, CFG)
    assert B.separation(v) == pytest.approx(gap, abs=1e-9)
    for side, sgn in (("left", -1), ("right", 1)):
        a, o = v["arms"][side], SETUP["arms"][side]
        assert a["base_xy"][0] == pytest.approx(o["base_xy"][0] + sgn * shift, abs=1e-9)        # outward
        assert a["base_xy"][1] == o["base_xy"][1] and a["yaw_deg"] == o["yaw_deg"] and a.get("pedestal_height", 0) == o.get("pedestal_height", 0)
    for k in ("table", "cameras", "home_joints_deg", "bird_eye_stand"):
        assert v[k] == SETUP[k]
    e = v["experiment"]
    assert e["id"] == "base_spacing_v2" and e["outward_shift_per_base_m"] == pytest.approx(shift) and e["baseline_gap_m"] == 0.90


@pytest.mark.parametrize("bad", [0.85, 0.70, 0.97, 1.10, 1.20])
def test_variant_from_gap_refuses_unregistered_closer_or_over_cap(bad):
    with pytest.raises(ValueError):
        B.variant_from_gap(SETUP, bad, CFG)


def test_variant_from_gap_refuses_changed_station():
    s = copy.deepcopy(SETUP); s["arms"]["left"]["base_xy"][0] = -0.5
    with pytest.raises(ValueError, match="baseline"):
        B.variant_from_gap(s, 0.95, CFG)


def test_materialized_setups_reproduce_and_hash():
    d = ROOT / "configs/experiments/base_spacing_v2"; man = json.loads((d / "MANIFEST.json").read_text())
    assert man["_source"]["baseline_setup_sha256"] == B.file_sha256(ROOT / "setup.json")
    for g in CFG["independent_variable"]["levels"]:
        p = d / f"setup_gap_{int(round(g * 100)):03d}.json"
        assert json.loads(p.read_text()) == B.variant_from_gap(SETUP, g, CFG)
        assert man[p.name]["sha256"] == B.file_sha256(p)


def test_support_split_side_edge_screen_passes_but_mount_support_pending():
    from crossbot.datagen import multitable as M
    for g in CFG["independent_variable"]["levels"]:
        v = B.variant_from_gap(SETUP, g, CFG); s = B.support_check(v, CFG)
        assert s["side_edge_screen_ok"] and min(r["side_edge_margin_m"] for r in s["per_base"].values()) >= 0.05      # G1a
        assert s["mount_support_status"] == "pending" and s["ok"] is False                                            # G1b blocks "complete support"
        c = B.static_collision_check(v, M.table_geometry(*M.NOMINAL), CFG)
        assert c["ok"], c["problems"]
    s = copy.deepcopy(SETUP); s["arms"]["left"]["base_xy"][0] = -0.86                     # plate past the side edge
    assert not B.support_check(s, CFG)["side_edge_screen_ok"]


def test_g1b_config_records_real_plate_facts_and_model_gap():
    ms = CFG["checks"]["support"]["mount_support"]
    assert ms["status"] == "pending" and "8 mm" in ms["model_gap"] and "5 mm" in ms["known"] and "73 mm" in ms["known"]
    assert any("tab direction" in u for u in ms["unconfirmed"])
    assert "G1b_mount_support" in CFG["gates"] and "G1a_side_edge_screen" in CFG["gates"] and "G1_support" not in CFG["gates"]


def _offline():
    return json.loads((ROOT / "docs/assets/base_spacing_v2/offline_checks.json").read_text())


def test_pending_mount_support_blocks_pilot_clearance_even_if_everything_else_passes():
    off = _offline(); g5 = {lv: True for lv in off["levels"]}
    r = B.pilot_clearance(CFG, off, g5=g5, coordinator_go=True)
    assert not r["cleared"] and len(r["blockers"]) == 1 and r["blockers"][0].startswith("G1b mount support/alignment pending")
    r0 = B.pilot_clearance(CFG, off)                                                     # as today: G1b + G5 + go missing
    assert not r0["cleared"] and any("G5" in b for b in r0["blockers"]) and any("coordinator" in b for b in r0["blockers"])


def test_pilot_clearance_not_trivially_blocked_once_g1b_verified():
    cfg = copy.deepcopy(CFG); cfg["checks"]["support"]["mount_support"]["status"] = "verified"
    off = _offline(); g5 = {lv: True for lv in off["levels"]}
    assert B.pilot_clearance(cfg, off, g5=g5, coordinator_go=True)["cleared"]
    off["levels"]["1.05"]["layouts"][0]["ik_all_required_ok"] = False
    assert not B.pilot_clearance(cfg, off, g5=g5, coordinator_go=True)["cleared"]


def test_original_offline_numbers_kept_and_labelled_old_fixed_baseline():
    lab = json.loads((ROOT / "docs/assets/base_spacing_v2/offline_checks_LABEL.json").read_text())
    assert lab["applies_to_sha256"] == B.file_sha256(ROOT / "docs/assets/base_spacing_v2/offline_checks.json")
    assert "OLD fixed-baseline" in lab["model"] and lab["G1b"]["status"] == "pending" and "G1a" in lab["read_as"]["support.ok"]


def test_kinematics_zero_pose_and_ik_roundtrip():
    c = K.Chain()
    assert np.allclose(c.fk([0] * 7)[:3, 3], [0.2065, 0.0, -0.0515], atol=1e-3)       # xArm-7 zero pose: flange (207, 0, 120.5) mm, TCP 172 mm below
    bT = K.base_T(SETUP, "left"); q = [math.radians(v) for v in SETUP["home_joints_deg"]]
    qt = np.array([0.3, -0.4, 0.2, 1.1, -0.3, 1.2, 0.5]); T = c.fk(qt, bT); R = T[:3, :3]; w = math.sqrt(1 + np.trace(R)) / 2
    quat = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    r = K.ik(c, bT, T[:3, 3], quat, K.seeds(q, 4, 0, c))
    assert r["ok"] and r["pos_err_mm"] < 1.0 and r["rot_err_deg"] < 0.5
    out = K.ik(c, bT, [3.0, 0.0, 1.0], quat, [q])                                         # 3 m away: must fail, not fake success
    assert not out["ok"]


def test_inter_arm_home_distance_grows_by_the_gap_increase():
    d = [B.inter_arm_home_distance(B.variant_from_gap(SETUP, g, CFG)) for g in CFG["independent_variable"]["levels"]]
    assert np.allclose(np.diff(d), 0.05, atol=1e-6)


def test_pilot_plans_matched_across_levels():
    d = ROOT / "docs/assets/base_spacing_v2/pilot_plans"; man = json.loads((ROOT / "configs/experiments/base_spacing_v2/MANIFEST.json").read_text())
    for side in ("left", "right"):
        rows = []
        for g in CFG["independent_variable"]["levels"]:
            t = f"{int(round(g * 100)):03d}"; p = json.loads((d / f"press_{side}_gap{t}.json").read_text())
            assert p["total_gap_m"] == g and p["setup_variant_sha256"] == man[f"setup_gap_{t}.json"]["sha256"] and "NOT RUN" in p["status"]
            rows.append([(r["layout"], r["task"], r["variant"], r["index"]) for r in p["tables"]])
        assert all(r == rows[0] for r in rows) and len(rows[0]) == 8 and all(x[1] == "press_button" for x in rows[0])


def test_recorder_records_base_spacing_meta():
    drv = (ROOT / "tools/datagen/multitable.py").read_text()
    assert '"base_spacing": BASE_SPACING_META' in drv and "CROSSBOT_SETUP" in drv and "setup_sha256" in drv
