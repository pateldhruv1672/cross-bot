"""press-qa-v1: recorder/exporter fixes for press episodes (numpy only, no Isaac).

Arm named in the instruction, applied lighting, per-step contact log, trimmed-failure labels, missing/invalid actions,
one train/heldout split policy, frame numbering."""
import json
from pathlib import Path
import numpy as np
import pytest
from crossbot.hal.episode import EpisodeWriter
from crossbot.datasets import lerobot_export as lx, skills as SK
from crossbot.datagen import contact_log as CLG

H, W, N, HZ = 24, 32, 10, 15
CAMS = ("left_wrist", "bird_eye")
ROOTS = {"left": "<env>/xarm_left", "right": "<env>/xarm_right"}
LIGHT = {"scale": 1.1, "yaw_deg": 20.0}


def _contacts(kinds=()):
    pairs = [{"a": a, "b": b, "steps": 1, "impulse_sum": 0.01, "max_step_impulse": 0.01} for a, b in kinds]
    return CLG.step_record(pairs, ROOTS, "right", "power")


def _meta(layout="R0", split="train", policy="layout-grouped-v1", arm="right", instruction="press the power button with the right arm", lighting=LIGHT, applied=LIGHT, **over):
    K = {"fx": 30.0, "fy": 30.0, "cx": W / 2, "cy": H / 2}
    m = {"source": "isaac_sim_test", "robot": "xarm7_bimanual", "arms": {"left": {}, "right": {}}, "record_hz": HZ,
         "calibration_id": "sim-test", "cameras": {c: {"K_color": K, "K_depth": K, "size": [W, H]} for c in CAMS},
         "task": "press_button", "variant": "power", "split": split, "split_policy": policy, "target_source": "privileged",
         "instruction": instruction, "expert": "curobo test",
         "scene": {"goal": {"type": "press", "button": "power", "arm": arm, "expect": {"power": True}, "machine_state": {}}, "lighting": lighting},
         "multitable": {"layout_id": layout, "lighting_applied": applied}}
    if policy is None:
        m.pop("split_policy")
    if applied == "absent":
        m["multitable"].pop("lighting_applied")
    m.update(over)
    return m


def _write(root, name="ep", n=N, success=True, contacts=lambda i: _contacts(), action=None, **meta_over):
    w = EpisodeWriter(str(root), name, _meta(**meta_over))
    rgb = np.full((H, W, 3), 90, np.uint8)
    for i in range(n):
        fr = {c: {"rgb": rgb, "depth_mm": np.full((H, W), 800, np.uint16), "aligned_mm": np.full((H, W), 800, np.uint16)} for c in CAMS}
        arms = {a: {"q": [0.0] * 7, "gripper": 0.0, "tcp_pos": [0, 0, 1], "tcp_quat": [1, 0, 0, 0]} for a in ("left", "right")}
        act = action(i) if action else {a: {"q": [0.0] * 7, "gripper": 0.0} for a in ("left", "right")}
        extra = {"contacts": contacts(i)} if contacts else {}
        w.write_step(1000.0 + i, arms, fr, {c: np.eye(4) for c in CAMS}, act, t_sensor={c: i / HZ for c in CAMS}, t_sim=i / HZ,
                     phase="press", buttons={"power": 0.004 if i == 4 else 0.0}, machine={"power": i >= 4}, **extra)
    w.close("success" if success else "failure", success=success)
    return Path(root) / name


def _gate(d, **item):
    ep = lx.load_item({"dir": d, **item}) if item else lx.load_item(d)
    return lx.gate_episode(ep), ep


# ----------------------------------------------------------------------------------------- contact log
def test_contact_classification():
    k = lambda a, b, acting="right", btn="power": CLG.classify(a, b, ROOTS, acting, btn)
    assert k("<env>/xarm_right/link7", "<env>/Magnifica/asset/btn_power/cap") == "press_target"
    assert k("<env>/xarm_right/link7", "<env>/Magnifica/asset/btn_rinse/cap") == "UNEXPECTED_wrong_button"
    assert k("<env>/xarm_left/link7", "<env>/Magnifica/asset/btn_power/cap") == "UNEXPECTED_idle_arm_on_target"
    assert k("<env>/xarm_right/link_base", "<env>/table") == "mount"
    assert k("<env>/xarm_right/link5", "<env>/table") == "UNEXPECTED_arm_scene"
    assert k("<env>/xarm_right/link5", "<env>/Magnifica/asset/body") == "UNEXPECTED_arm_scene"
    assert k("<env>/xarm_right/left_finger", "<env>/xarm_right/right_finger") == "self"
    assert k("<env>/xarm_right/link6", "<env>/xarm_left/link6") == "UNEXPECTED_arm_arm"


def test_contact_router_per_table_and_drain():
    r = CLG.ContactRouter()
    r.add("/World/envs/env_3/xarm_right/link7", "/World/envs/env_3/Magnifica/asset/btn_power/cap", 0.02)
    r.add("/World/envs/env_3/xarm_right/link7", "/World/envs/env_3/Magnifica/asset/btn_power/cap", 0.05)
    r.add("/World/envs/env_1/xarm_left/link_base", "/World/envs/env_1/table", 0.0)
    rows = r.drain(3)
    assert rows == [{"a": "<env>/Magnifica/asset/btn_power/cap", "b": "<env>/xarm_right/link7", "steps": 2, "impulse_sum": 0.07, "max_step_impulse": 0.05}]
    assert r.drain(3) == [] and len(r.drain(1)) == 1


def test_contact_gate(tmp_path):
    g, _ = _gate(_write(tmp_path / "ok"))
    assert g["ok"], g["errors"]
    g, _ = _gate(_write(tmp_path / "none", contacts=None))
    assert any("contact log missing" in e for e in g["errors"])
    bad = lambda i: _contacts([("<env>/xarm_right/link5", "<env>/Magnifica/asset/body")] if i == 6 else [])
    g, _ = _gate(_write(tmp_path / "hit", contacts=bad))
    assert any("unexpected robot contact" in e and "kept step 6" in e for e in g["errors"]), g["errors"]


# ----------------------------------------------------------------------------------------- arm in the instruction
def test_arm_instruction():
    assert SK.arm_instruction("press the power button", "left") == "press the power button with the left arm"
    assert SK.arm_instruction("press the power button with the left arm", "left").count("left arm") == 1
    assert SK.arm_instruction("press the power button", None) == "press the power button"
    assert SK.instruction_arm("use the right arm and the left arm") == "both"


def test_gate_requires_acting_arm_in_instruction(tmp_path):
    # recorded text names the wrong arm: refused (never silently rewritten)
    g, _ = _gate(_write(tmp_path / "b", instruction="press the power button with the left arm"))
    assert any("does not name the acting arm (right)" in e for e in g["errors"]), g["errors"]
    # no explicit acting arm at all: refused
    g, _ = _gate(_write(tmp_path / "n", arm=None, instruction="press the power button"))
    assert any("without an explicit acting arm" in e for e in g["errors"]), g["errors"]
    # legacy text without an arm + explicit goal.arm: the exported task names the arm
    g, ep = _gate(_write(tmp_path / "a", instruction="press the power button"))
    assert g["ok"], g["errors"]
    assert lx.task_text(ep) == "press the power button with the right arm"
    # legacy recording without the arm: the export item's armed skill instruction satisfies the gate and is the task
    d = _write(tmp_path / "c", instruction="press the power button")
    item = {"skill": {"name": "press_button", "id": 0, "arg": 0, "arms": ["right"], "instruction": "press the power button"}}
    g, ep = _gate(d, **item)
    assert g["ok"], g["errors"]
    assert lx.task_text(ep) == "press the power button with the right arm"


# ----------------------------------------------------------------------------------------- lighting
def test_effective_lighting_uses_applied_values(tmp_path):
    other = {"scale": 0.8, "yaw_deg": -40.0}
    ep = lx.load_episode(_write(tmp_path / "a", lighting=other, applied=LIGHT))
    li = lx.effective_lighting(ep["meta"])
    assert li == {"lighting": LIGHT, "source": "multitable.lighting_applied", "scene_field_stale": True}
    g, _ = _gate(_write(tmp_path / "b", applied="absent"))
    assert any("lighting_applied" in e for e in g["errors"])


# ----------------------------------------------------------------------------------------- actions
@pytest.mark.parametrize("bad,needle", [
    (lambda i: {"left": {"q": [0.0] * 7, "gripper": 0.0}, "right": None} if i == 3 else None, "action missing"),
    (lambda i: {"left": {"q": [0.0] * 7, "gripper": 0.0}, "right": {"q": [float("nan")] + [0.0] * 6, "gripper": 0.0}} if i == 2 else None, "non-finite"),
    (lambda i: {"left": {"q": [0.0] * 7, "gripper": 1.5}, "right": {"q": [0.0] * 7, "gripper": 0.0}} if i == 5 else None, "outside 0..1")])
def test_gate_rejects_missing_or_invalid_actions(tmp_path, bad, needle):
    ok = {a: {"q": [0.0] * 7, "gripper": 0.0} for a in ("left", "right")}
    g, _ = _gate(_write(tmp_path, action=lambda i: bad(i) or ok))
    assert any(needle in e for e in g["errors"]), g["errors"]


# ----------------------------------------------------------------------------------------- frame numbering
def test_frame_numbering(tmp_path):
    d = _write(tmp_path / "a")
    rows = (d / "steps.jsonl").read_text().splitlines(); r = json.loads(rows[4]); r["i"] = 7; rows[4] = json.dumps(r)
    (d / "steps.jsonl").write_text("\n".join(rows) + "\n")
    ep = lx.load_episode(d); ep.update(start=0, end=N, source_steps=N)
    assert any("step index 7 != 4" in m for m in lx.numbering_problems(ep))
    d2 = _write(tmp_path / "b"); (d2 / "frames" / "000005.npz").rename(d2 / "frames" / "000011.npz")
    ep = lx.load_episode(d2); ep.update(start=0, end=N, source_steps=N)
    assert any("000006.npz at position 5 != 000005.npz" in m for m in lx.numbering_problems(ep)), lx.numbering_problems(ep)
    # a trim keeps source numbering: start=2 -> first kept row is step 2 / 000002.npz
    ep = lx.load_item({"dir": _write(tmp_path / "c"), "start": 2})
    assert lx.numbering_problems(ep) == []
    with np.load(ep["frames"][0]) as z:
        f = lx.frame_dict(ep, lx.profile_for(ep["meta"]), 0, z, "rgb", np.zeros(7, np.int64), ep["rows"][0]["t_wall"], 0.015, set())
    assert int(f["source.frame_index"][0]) == 2 and int(f["aux.contact_unexpected"][0]) == 0


# ----------------------------------------------------------------------------------------- trimmed failures
def test_trim_never_turns_a_failure_into_success(tmp_path):
    d = _write(tmp_path / "fail", success=False)
    ver = {"ok": True}
    lab = lx.episode_labels(lx.load_item({"dir": d, "start": 2, "verifier": ver}), diagnostic=False)
    assert lab["segment_kind"] == "trim" and lab["success"] is False and lab["episode_manifest_success"] is False
    lab = lx.episode_labels(lx.load_item({"dir": d, "start": 2, "end": 8, "verifier": ver}), diagnostic=False)
    assert lab["segment_kind"] == "trim" and lab["success"] is False             # an undeclared head+tail cut is still a trim
    lab = lx.episode_labels(lx.load_item({"dir": d, "start": 2, "end": 8, "verifier": ver, "segment_kind": "skill_clip"}), diagnostic=False)
    assert lab["segment_kind"] == "skill_clip" and lab["success"] is True       # explicitly declared sub-skill clip only
    ok = _write(tmp_path / "ok")
    assert lx.episode_labels(lx.load_item({"dir": ok, "start": 2, "verifier": {"ok": False}}), diagnostic=False)["success"] is False
    assert lx.episode_labels(lx.load_item({"dir": ok, "start": 2, "verifier": ver}), diagnostic=False)["success"] is True


# ----------------------------------------------------------------------------------------- one split policy
def test_split_policy_file_and_layouts():
    pol = SK.split_policy()
    assert pol["policy"] == "layout-grouped-v1" and set(pol["heldout_layouts"]) == {"L5", "R1"}
    assert SK.layout_split("L5") == "heldout" and SK.layout_split("R0") == "train"
    assert SK.normalize_split("val") == SK.normalize_split("test") == "heldout"


@pytest.mark.parametrize("layout,split,policy,expect,conflict", [
    ("R0", "train", "layout-grouped-v1", "train", None),
    ("R1", "heldout", "layout-grouped-v1", "heldout", None),
    ("R0", "heldout", "layout-grouped-v1", "train", "under the same policy"),
    ("R0", "val", None, "train", "excluded, never relabelled"),       # legacy job split on a train layout
    ("R0", "test", None, "train", "excluded, never relabelled"),
    ("R1", "train", None, "heldout", None),                           # legacy train on a held-out layout: held out
])
def test_canonical_split(tmp_path, layout, split, policy, expect, conflict):
    ep = lx.load_item(_write(tmp_path, layout=layout, split=split, policy=policy))
    lab = lx.episode_labels(ep, diagnostic=False)
    assert lab["split"] == expect and lab["held_out"] == (expect == "heldout")
    c = lab["split_policy"]["conflict"]
    assert (c is None) if conflict is None else (conflict in c), c
    g = lx.gate_episode(ep)
    assert any("split conflict" in e for e in g["errors"]) == (conflict is not None)


def test_export_item_split_must_agree(tmp_path):
    g, _ = _gate(_write(tmp_path, layout="R0"), split="heldout")
    assert any("export item split" in e for e in g["errors"])


def test_recorder_meta_fields_compile():
    """The recorder patch (tools/datagen/collect.py, multitable.py) names the arm via the same helper and the same policy."""
    src = (Path(__file__).resolve().parents[1] / "tools/datagen/collect.py").read_text()
    assert "arm_instruction(sc[\"instruction\"]" in src and "_CONTACT_HOOK" in src
    mt = (Path(__file__).resolve().parents[1] / "tools/datagen/multitable.py").read_text()
    for needle in ("lighting_sampled=sc.get(\"lighting\")", "SKD.layout_split(c.layout[\"id\"])", "poll_contacts()", "PhysxContactReportAPI.Apply"):
        assert needle in mt, needle
