"""Data-generation pipeline: pure-Python parts (no Isaac, no cuRobo)."""
import json, math, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crossbot.datagen import config, machine, objects, randomize, success, world  # noqa: E402


def test_task_split_sums_to_800_and_is_deterministic():
    c = config.load(); js = config.jobs(c)
    main = [j for j in js if not c["tasks"][j.task].get("separate_budget")]
    assert len(main) == c["total_successful"] == 800
    assert {j.task for j in js if c["tasks"][j.task].get("separate_budget")} == {"cup_place_open"}
    assert [j.seed for j in js] == [j.seed for j in config.jobs(c)]
    for t in c["tasks"].values():
        assert sum(config.variant_counts(t).values()) == t["episodes"]
    retry = config.Job(js[0].task, js[0].variant, js[0].index, js[0].split, attempt=1)
    assert retry.seed != js[0].seed


def test_buttons_match_coffee_env_machine():
    sys.path.insert(0, str(ROOT / "tools" / "envs"))
    import coffee_station as cs
    bt = cs.MAGNIFICA["buttons"]
    assert tuple(bt["labels"]) == machine.BUTTONS == tuple(config.load()["buttons"])
    assert math.isclose(machine.TRAVEL_M, bt["travel_m"]) and math.isclose(machine.PRESS_M, -bt["pressed_below_m"])


def test_machine_state_machine():
    p = machine.ButtonPanel()
    p.update(0.0, {"one_cup": 0.004}); assert p.state.brewing is None          # off: nothing
    p.update(0.1, {"one_cup": 0.0})
    p.update(0.2, {"power": 0.0035}); assert p.state.power
    p.update(0.3, {"power": 0.0005})
    p.update(0.4, {"one_cup": 0.0031}); assert p.state.brewing == "one_cup"
    p.update(0.45, {"one_cup": 0.0020}); assert p.down["one_cup"]           # hysteresis: still down
    p.update(0.5, {"one_cup": 0.0}); assert not p.down["one_cup"]
    p.update(30.0, {}); assert p.state.brewing is None


def test_button_success_checker():
    p = machine.ButtonPanel(machine.MachineState(power=False))
    for t, x in enumerate([0, 0.001, 0.0035, 0.0038, 0.001, 0.0]):
        p.update(t * 0.1, {"power": x, "one_cup": 0.0002})
    r = success.button_task(p.presses, p.max_travel, "power", {"power": True}, p.state.snapshot(), {"power": 0.0}, 3.0, 1.5)
    assert r["ok"], r
    r = success.button_task(p.presses, {**p.max_travel, "one_cup": 0.002}, "power", {"power": True}, p.state.snapshot(), {"power": 0.0}, 3.0, 1.5)
    assert not r["ok"] and "other buttons" in r["reason"]


def test_place_checker():
    track = [{"pos": [0.1, 0.2, 0.9], "quat": [1, 0, 0, 0]}] * 10
    assert success.placed(track, [0.1, 0.21], 0.9, 0.025, 15, 0.5, [False] * 10, 15)["ok"]
    tipped = [{"pos": [0.1, 0.2, 0.9], "quat": [math.cos(0.3), math.sin(0.3), 0, 0]}] * 10
    assert not success.placed(tipped, [0.1, 0.2], 0.9, 0.025, 15, 0.5, [False] * 10, 15)["ok"]
    assert not success.placed(track, [0.1, 0.2], 0.9, 0.025, 15, 0.5, [True] * 10, 15)["ok"]


def test_objects_fit_the_gripper():
    rng = np.random.default_rng(0)
    for fam in objects.FAMILIES:
        for k in range(50):
            o = objects.sample_instance(rng, fam, "x", scale=(0.9, 1.1))
            if fam in objects.ASSET_FAMILIES:
                # scanned assets keep their measured size (D00864 sleeve 73.6 mm: 10 mm total clearance at the 84 mm
                # pad gap, not 12), and their grasp z is a TCP height chosen for the fingertips, which sit 10 mm above
                # the xArm TCP: check that the tips land inside the object instead
                if o.grasp.get("grasp") == "outside_flange":
                    # D00864 lid flange (81.2 mm) against the SIMULATED finger opening (collision inner faces 89 mm,
                    # crossbot.datagen.lid.GRIPPER_OPEN_GAP_M): 3.9 mm per side. The real gripper spec (86 mm stroke,
                    # GRIPPER_MAX_OPEN_M 84 mm) would leave ~1.4 mm per side: sim-only grasp, flagged in the docs.
                    from crossbot.datagen.lid import GRIPPER_OPEN_GAP_M
                    assert o.grasp["width"] <= GRIPPER_OPEN_GAP_M - 0.007 + 1e-9
                else:
                    assert o.grasp["width"] <= objects.GRIPPER_MAX_OPEN_M - 0.008 + 1e-9
                assert 0 < o.grasp["z"] + 0.010 < o.height()
                continue
            assert o.grasp["width"] <= objects.GRIPPER_MAX_OPEN_M - 0.012 + 1e-9
            assert 0 < o.grasp["z"] < o.height()


def test_sampler_scenes_are_valid_and_respect_splits():
    c = config.load(); S = randomize.SceneSampler(c); ok = 0
    for j in config.jobs(c)[::7]:
        sc = S.sample(j)
        if "error" in sc:
            continue
        ok += 1
        json.dumps(sc)                                              # serialisable
        assert sc["goal"]["arm_role"] in ("A", "B", "auto") and sc["instruction"]
        cols = {o["color"] for o in sc["objects"]}
        fams = {o["family"] for o in sc["objects"]}
        if j.split != "test":
            assert not cols & set(objects.HELDOUT_COLORS) and "tea_box" not in fams
        xy = [np.array(o["pos"][:2]) for o in sc["objects"] if o["pos"][2] <= sc["top"] + 1e-6]
        for a in range(len(xy)):
            for b in range(a + 1, len(xy)):
                assert np.linalg.norm(xy[a] - xy[b]) > 0.04
    assert ok > 80


def test_grasp_candidates_point_down():
    o = objects.sample_instance(np.random.default_rng(1), "small_box", "b"); o.pos = [0.1, -0.1, 0.9]; o.yaw_deg = 30
    for g in world.grasp_candidates(o.to_dict()):
        w, x, y, z = g["quat"]
        zz = 1 - 2 * (x * x + y * y)                                 # tool z . world z
        assert zz < -0.999 and g["pos"][2] > 0.9
