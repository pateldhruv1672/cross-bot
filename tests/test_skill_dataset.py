"""Skill-first dataset helpers: press verifier, grouped splits, inventory classes, segment export provenance."""
import json
from pathlib import Path
import numpy as np
import pytest
from crossbot.hal.episode import EpisodeWriter
from crossbot.datasets import skills as SK
from crossbot.datasets import lerobot_export as lx

H, W, N, HZ = 48, 64, 14, 15


def _press(root, name="p0", seed=7, button="one_cup", travel_mm=4.0, other_mm=0.0, end_released=True, idle_motion=0.0,
           expect_ok=True, success=True, stale=False):
    rng = np.random.default_rng(seed)
    K = {"fx": 60.0, "fy": 60.0, "cx": W / 2, "cy": H / 2}
    goal = {"type": "press", "button": button, "expect": {"brewing": button}, "machine_state": {"power": True}, "arm": "left"}
    meta = {"source": "isaac_test", "robot": "xarm7_bimanual", "arms": {"left": {}, "right": {}}, "record_hz": HZ, "calibration_id": "sim",
            "cameras": {"bird_eye": {"K_color": K, "K_depth": K, "size": [W, H]}}, "task": "press_button", "variant": button, "seed": seed,
            "split": "train", "target_source": "privileged", "instruction": "brew one cup of coffee", "expert": "curobo test",
            "scene": {"goal": goal}}
    w = EpisodeWriter(str(root), name, meta); base = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    for i in range(N):
        t = (i + 1) / HZ; ph = i / (N - 1)
        tv = travel_mm / 1000 * np.sin(np.pi * ph) if end_released else travel_mm / 1000 * min(1, 2 * ph)
        btn = {b: 0.0 for b in SK.BUTTONS}; btn[button] = tv; btn["two_cups" if button != "two_cups" else "rinse"] = other_mm / 1000 * np.sin(np.pi * ph)
        mach = {"power": True, "brewing": (button if expect_ok and i > N // 2 else None)}
        rgb = (255 - base) if (stale and i == 0) else base.copy()
        fr = {"bird_eye": {"rgb": rgb, "depth_mm": np.full((H, W), 900, np.uint16), "aligned_mm": np.full((H, W), 900, np.uint16)}}
        qL = [0.05 * i] * 7; qR = [idle_motion * ph] * 7
        arms = {"left": {"q": qL, "gripper": 1.0}, "right": {"q": qR, "gripper": 0.0}}
        act = {"left": {"q": [0.05 * (i + 1)] * 7, "gripper": 1.0}, "right": {"q": qR, "gripper": 0.0}}
        w.write_step(1000 + i, arms, fr, {"bird_eye": np.eye(4)}, act, t_sim=t, phase="press", buttons=btn, machine=mach,
                     object_pose={"pos": [0.1, 0.2, 0.9], "quat": [1, 0, 0, 0]})
    w.close("success" if success else "failure", success=success)
    return Path(root) / name


def test_verify_press_pass(tmp_path):
    v = SK.verify_press(lx.load_episode(_press(tmp_path)))
    assert v["ok"], v
    assert v["checks"]["target_max_travel_mm"] >= 3.5 and v["checks"]["other_max_travel_mm"] < 0.5


@pytest.mark.parametrize("kw", [{"travel_mm": 2.0}, {"other_mm": 1.5}, {"end_released": False}, {"idle_motion": 0.05}, {"expect_ok": False}])
def test_verify_press_rejects(tmp_path, kw):
    assert not SK.verify_press(lx.load_episode(_press(tmp_path, **kw)))["ok"]


def test_siblings_share_split_group():
    a = {"seed": 123, "episode": "x__a0"}; b = {"seed": 123, "episode": "x__a0_rerecorded"}
    assert SK.split_group(a) == SK.split_group(b)
    assert SK.assign_split(SK.split_group(a)) == SK.assign_split(SK.split_group(b))
    frac = np.mean([SK.assign_split(f"seed:{i}", 0.2) == "heldout" for i in range(2000)])
    assert 0.15 < frac < 0.25


def test_classify_rules():
    base = {"schema": "crossbot-episode/v1", "robot": "xarm7_bimanual", "steps": 10, "frames_files": 10, "hash_ok": True,
            "manifest": {"success": True}, "action_rows_complete": 10, "setup_sha_lf": SK.FINAL_STATION_SETUP_SHA,
            "phases": ["approach", "press"], "task": "press_button", "target_source": "privileged", "version_fields": {}}
    assert SK.classify(base, {"ok": True})["class"] == "usable_for_training"
    assert SK.classify({**base, "setup_sha_lf": "old"}, {"ok": True})["class"] == "diagnostic_only"
    assert SK.classify({**base, "phases": ["lift", "carry"], "task": "cup_place"})["class"] == "diagnostic_only"     # held object, old planner
    assert SK.classify({**base, "manifest": {"success": False}, "phases": ["lift"], "task": "cup_place"})["class"] == "failure_library"
    assert SK.classify({**base, "action_rows_complete": 3})["class"] == "unusable"
    assert SK.classify({**base, "robot": "g1_29dof_revo2"})["class"] == "other_embodiment"
    assert SK.classify({**base, "run": "perception_validation_v3"})["class"] == "diagnostic_only"
    assert SK.classify(base, {"ok": False})["class"] == "diagnostic_only"


def test_setup_hash_is_line_ending_independent():
    lf = b'{\n "a": 1\n}\n'
    assert SK.setup_sha_lf(None, lf) == SK.setup_sha_lf(None, lf.replace(b"\n", b"\r\n"))


def test_segment_keeps_source_rows_and_labels(tmp_path):
    d = _press(tmp_path)
    ep = lx.load_item({"dir": str(d), "start": 2, "end": 10, "verifier": {"ok": True}, "segment_kind": "skill_clip",
                       "skill": {"id": 0, "arg": 1, "arms": ["left"]}})
    assert len(ep["rows"]) == 8 and ep["rows"][0]["i"] == 2 and ep["source_steps"] == N
    lab = lx.episode_labels(ep, diagnostic=True)
    assert lab["success"] is True and lab["success_source"] == "segment verifier"
    ep2 = lx.load_item({"dir": str(d), "start": 2, "end": 10, "verifier": {"ok": False}, "segment_kind": "skill_clip"})
    assert lx.episode_labels(ep2, diagnostic=True)["success"] is False
    prof = lx.profile_for(ep["meta"])
    with np.load(ep["frames"][0]) as z:
        f = lx.frame_dict(ep, prof, 0, z, "rgb", np.zeros(7, np.int64), ep["rows"][0]["t_wall"], 0.015, set())
    assert int(f["source.frame_index"][0]) == 2 and np.isclose(f["time.sim_s"][0], 3 / HZ)
    assert f["aux.action_mask"].tolist() == [1] * 8 + [0] * 8 and int(f["skill.arg"][0]) == 1
    with pytest.raises(ValueError):
        lx.load_item({"dir": str(d), "start": 9, "end": 4})


def test_skill_export_round_trip(tmp_path):
    pytest.importorskip("lerobot", reason="LeRobot not installed in this environment")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    items = []
    for k, b in enumerate(("one_cup", "rinse")):
        d = _press(tmp_path / "raw", f"p{k}", seed=10 + k, button=b)
        ep = lx.load_episode(d)
        items.append({"dir": str(d), "start": 1, "end": None, "verifier": SK.verify_press(ep, 1), "split_group": SK.split_group(ep["meta"]),
                      "skill": {"name": "press_button", "id": 0, "arg": SK.BUTTONS.index(b), "arms": ["left"], "instruction": f"press the {b} button"}})
    lx.export(items, tmp_path / "ds", "test/skills", "rgb", diagnostic=True)
    ds = LeRobotDataset("test/skills", root=tmp_path / "ds", video_backend="pyav")
    assert ds.num_episodes == 2 and len(ds) == 2 * (N - 1)
    it = ds[0]
    assert it["task"] == "press the one_cup button with the left arm" and int(it["source.frame_index"]) == 1 and int(it["skill.arg"]) == 1
    prov = [json.loads(l) for l in (tmp_path / "ds" / "meta" / "crossbot_episodes.jsonl").read_text().splitlines()]
    assert prov[0]["segment"] == {"start": 1, "end": N, "source_steps": N} and prov[0]["source_episode_id"].startswith("p0@")


def test_normalize_meta_parses_repr_fields():
    m = lx.normalize_meta({"scene": "{'goal': {'type': 'press', 'button': 'rinse', 'arm': 'right'}}", "multitable": "{'layout_id': 'R3'}",
                           "machine_pose": "not a dict", "instruction": "x"})
    assert m["scene"]["goal"]["button"] == "rinse" and m["multitable"]["layout_id"] == "R3"
    assert m["machine_pose"] == "not a dict" and set(m["_repr_fields_parsed"]) == {"scene", "multitable"}
    assert lx.normalize_meta({"scene": "{__import__('os')}"})["scene"] == "{__import__('os')}"     # never evaluated
