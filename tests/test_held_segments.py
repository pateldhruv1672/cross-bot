"""Round 6: held segments always carry the held object; 32-slot capacity is consistent across consumers; support
detection; the dense path gate; fill-dependent spill-PROXY limits."""
import ast, math, re
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
COLLECT = (ROOT / "tools/datagen/collect.py").read_text()
PLAN_CALLS = {"pl.plan_waypoints", "pl.plan_pose", "carry_plan"}
# run_press closes the gripper into a fist to press buttons: nothing is held there
NO_OBJECT_GRIP = {"run_press"}


def _held_plan_calls(source: str):
    """(function, line, call, has_held_object) for every plan call issued while the arm holds an object: after
    _side_pick(...) or ep.grip(..., C.GRIPPER_CLOSED) and before ep.grip(..., C.GRIPPER_OPEN), in source order."""
    tree = ast.parse(source); out = []

    def units(node):
        for n in ast.walk(node):
            if isinstance(n, ast.FunctionDef):
                yield n

    def own_calls(fn):
        nested = [n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n is not fn]
        inner = {id(c) for f in nested for c in ast.walk(f)}
        return sorted((c for c in ast.walk(fn) if isinstance(c, ast.Call) and id(c) not in inner), key=lambda c: (c.lineno, c.col_offset))
    for fn in units(tree):
        held = False
        for c in own_calls(fn):
            f = ast.unparse(c.func); txt = ast.unparse(c)
            if f == "_side_pick":
                held = True; continue
            if f == "ep.grip" and fn.name not in NO_OBJECT_GRIP:
                held = "GRIPPER_CLOSED" in txt or (held and "GRIPPER_OPEN" not in txt); continue
            if f in PLAN_CALLS and held:
                if f == "carry_plan":
                    ok = len(c.args) >= 6 and not (isinstance(c.args[5], ast.Constant) and c.args[5].value is None)
                else:
                    kw = {k.arg: k.value for k in c.keywords}
                    ok = "attach" in kw and not (isinstance(kw["attach"], ast.Constant) and kw["attach"].value is None)
                out.append((fn.name, c.lineno, f, ok))
    return out


def test_every_held_plan_passes_the_held_object():
    calls = _held_plan_calls(COLLECT)
    missing = [c for c in calls if not c[3]]
    assert not missing, missing
    assert len(calls) >= 14                                   # carries, slides, lowers, descents, lid lift/carry/align/seat
    names = {c[0] for c in calls}
    assert {"run_pick_place", "run_to_spout", "run_from_spout", "run_lid_close", "run_side_place", "run_lift_hold"} <= names


def test_held_check_catches_a_dropped_attach():
    old = 'attach=held_on(ep, o, obs, spot[:2], goal["z_base"]), other_held'
    assert old in COLLECT
    mutated = COLLECT.replace(old, "other_held", 1)                     # spout lower without the held cup
    assert any(not c[3] and c[0] == "run_to_spout" for c in _held_plan_calls(mutated))
    mutated2 = COLLECT.replace('attach=lid_held("seat")', "attach=None", 1)
    assert mutated2 != COLLECT and any(not c[3] and c[0] == "run_lid_close" for c in _held_plan_calls(mutated2))


def test_attach_slot_capacity_is_consistent():
    from crossbot.datagen import held_spheres as HS
    from crossbot.datagen.curobo_service import ATTACH_SLOTS_DEFAULT, config_attach_slots
    gen = (ROOT / "tools/datagen/make_planning_config.py").read_text()
    g = int(re.search(r"ATTACH_SLOTS = (\d+)", gen).group(1))
    assert config_attach_slots() == g == ATTACH_SLOTS_DEFAULT == 32
    n32 = len(HS.cup_spheres(__import__("crossbot.datagen.objects", fromlist=["asset_config"]).asset_config("D00864"), HS.LAYOUT_32))
    assert n32 <= g and HS.layout_for_slots(g) is HS.LAYOUT_32 and HS.layout_for_slots(16) is HS.LAYOUT
    with pytest.raises(ValueError):
        HS.layout_for_slots(12)
    assert "HELD_LAYOUT = HS.layout_for_slots(HELD_SLOTS)" in COLLECT and "HS.cup_spheres(ACFG, HELD_LAYOUT)" in COLLECT


def _fn(name, ns=None):
    tree = ast.parse(COLLECT); fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = ns if ns is not None else {"np": np, "math": math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "collect.py", "exec"), ns); return ns[name]


def test_support_under_finds_the_intended_contact():
    su = _fn("support_under")
    yaw90 = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
    boxes = [{"name": "table", "dims": [1.8, 0.9, 0.04], "pos": [0, 0, 0.88]},
             {"name": "machine_drip_tray", "dims": [0.191, 0.0755, 0.0284], "pos": [-0.6346, -0.0574, 0.9287], "quat": yaw90},
             {"name": "machine_portafilter", "dims": [0.106, 0.0628, 0.0371], "pos": [-0.6334, -0.0574, 1.0958], "quat": yaw90}]
    assert su(boxes, [-0.62, -0.06], 0.9429) == ["machine_drip_tray"]          # tray top 0.9429, footprint rotated
    assert su(boxes, [0.2, 0.1], 0.90) == ["table"]
    assert su(boxes, [-0.62, 0.05], 0.9429) == []                              # outside the rotated tray footprint


def test_path_clearance_is_certified_and_sees_other_spheres():
    from crossbot.datagen.curobo_service import path_clearance, PAD
    b = {"name": "wall", "pos": [0.0, 0.0, 0.0], "dims": [0.02, 1.0, 1.0]}
    seq = np.array([[[0.10, 0, 0, 0.01]], [[0.09, 0, 0, 0.01]], [[0.08, 0, 0, 0.01]]])
    c = path_clearance(seq, [b])
    assert abs(c["min_m"] - (0.08 - 0.01 - PAD - 0.01)) < 1e-9 and abs(c["step_max_m"] - 0.01) < 1e-12
    assert abs(c["certified_m"] - (c["min_m"] - 0.005)) < 1e-12 and c["index"] == 2
    c2 = path_clearance(seq, [dict(b, pad_scale=0.0)], spheres=[[0.10, 0.03, 0, 0.015]])
    assert c2["obstacle"] == "other_arm_or_held" and abs(c2["min_m"] - (0.03 - 0.025)) < 1e-9


def test_spill_proxy_limits():
    from crossbot.datagen import fill as F
    from crossbot.datagen.objects import asset_config
    cfg = asset_config("D00864")
    assert abs(F.accel_tilt_deg(0.5) - math.degrees(math.atan(0.5 / 9.81))) < 1e-12 and 2.9 < F.accel_tilt_deg(0.5) < 2.95
    full = F.spill_limits(cfg, 1.0)
    assert 15.0 < full["proxy_deg"] < 16.0
    assert full["plan_max_deg"] <= full["proxy_deg"] - full["accel_tilt_deg"] - F.SPILL_MARGIN_DEG + 1e-9
    assert full["plan_max_deg"] < full["abort_deg"] < full["proxy_deg"] - full["accel_tilt_deg"]
    assert "PROXY" in full["label"] and "not spill-safe" in full["label"]
    e = F.spill_limits(cfg, 0.0); assert e["proxy_deg"] is None and (e["plan_max_deg"], e["abort_deg"]) == (15.0, 20.0)
    p = [F.spill_limits(cfg, f)["abort_deg"] for f in np.linspace(0.05, 1.0, 20)]
    assert all(b <= a + 1e-9 for a, b in zip(p, p[1:]))                     # fuller -> stricter
    assert "FILL.spill_limits(ACFG, self.fill_fraction or 0.0)[\"abort_deg\"]" in COLLECT


def test_lid_model_fits_slots_and_never_extends_below_the_lid():
    from crossbot.datagen import held_spheres as HS
    S = HS.lid_spheres(0.0933)
    assert len(S) == 32 <= 32
    assert (S[:, 2] - S[:, 3]).min() >= 0.0933 - 1e-9                # nothing below the skirt bottom
    assert (S[:, 2] + S[:, 3]).max() <= 0.0933 + 0.0181 + 1e-9         # nothing above the dome top
    assert (np.hypot(S[:, 0], S[:, 1]) + S[:, 3]).max() <= 0.041 + 0.002 + 1e-9
    # size variants pass the scaled layout; None (the 1.00x default) means held_spheres.LID_LAYOUT
    assert "HS.lid_spheres(LID_FRAME_BASE, LID_SPHERE_LAYOUT)" in COLLECT and "LID_ALIGN_ABOVE_M = 0.022" in COLLECT
    assert "LID_SPHERE_LAYOUT = None" in COLLECT
    assert np.allclose(HS.lid_spheres(0.0933, None), S)


def test_spout_target_shifts_away_from_the_wand():
    ns = {"np": np, "math": math}
    tree = ast.parse(COLLECT)
    # spout_targets reads opt-in fix knobs through _fx (FIX is None outside a fix run: defaults apply)
    ns["FIX"] = None
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("spout_targets", "_fx")) or
            (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("SPOUT_PROFILE", "SPOUT_DROP_M", "SPOUT_SLIDE_M") for t in n.targets))]
    exec(compile(ast.Module(body=body, type_ignores=[]), "c", "exec"), ns)
    md = [1.0, 0.0]; spout = [-0.65, -0.057]
    for wand_y, want_y in ((0.0535, -0.004), (-0.17, 0.004)):
        spot, ins, pre, drop = ns["spout_targets"](spout, 0.9429, [0, 0, 0], [-1, 0, 0], md, profile=True, wand_xy=[-0.65, wand_y])
        assert abs(spot[0] - (spout[0] + 0.014)) < 1e-12 and abs(spot[1] - (spout[1] + want_y)) < 1e-12
    spot, *_ = ns["spout_targets"](spout, 0.9429, [0, 0, 0], [-1, 0, 0], md, profile=False, wand_xy=[-0.65, 0.0535])
    assert abs(spot[0] - spout[0]) < 1e-12 and abs(spot[1] - spout[1]) < 1e-12


def test_every_held_plan_passes_the_other_arms_held_object():
    tree = ast.parse(COLLECT); missing = []
    for fn_name, line, call, ok in _held_plan_calls(COLLECT):
        node = next(c for c in ast.walk(tree) if isinstance(c, ast.Call) and c.lineno == line and ast.unparse(c.func) == call)
        if call == "carry_plan":
            has = len(node.args) >= 7 or any(k.arg == "other_held" for k in node.keywords)
        else:
            has = any(k.arg == "other_held" for k in node.keywords)
        if not has:
            missing.append((fn_name, line, call))
    assert not missing, missing


def test_other_arm_held_models_are_typed_and_fail_closed():
    import types
    from crossbot.datagen import held_spheres as HS
    from crossbot.datagen.objects import asset_config
    poses = {"/cup": {"pos": [0.1, 0.2, 0.9], "quat": [1, 0, 0, 0]}, "/lid": {"pos": [0.3, 0.2, 0.9], "quat": [1, 0, 0, 0]}}
    ns = {"np": np, "math": math, "HS": HS, "ACFG": asset_config("D00864"), "HELD_LAYOUT": HS.LAYOUT_32, "LID_FRAME_BASE": 0.0933, "LID_SPHERE_LAYOUT": None,
          "T": types.SimpleNamespace(body_pose=lambda p: poses[p])}
    tree = ast.parse(COLLECT); body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_other_held", "_holding")]
    exec(compile(ast.Module(body=body, type_ignores=[]), "c", "exec"), ns)
    ep = types.SimpleNamespace(obj_path="/cup", lid_path="/lid", holding={"left": None, "right": None})
    assert ns["_other_held"](ep, "left") is None
    ep.holding["right"] = ns["_holding"]({"kind": "cup_asset", "id": "cup"}); S = ns["_other_held"](ep, "left")
    assert len(S) == 30 and abs(np.mean([s[0] for s in S]) - 0.1) < 0.01
    ep.holding["right"] = {"kind": "lid"}; S = ns["_other_held"](ep, "left")
    assert len(S) == 32 and min(s[2] - s[3] for s in S) >= 0.9 + 0.0933 - 1e-9
    ep.holding["right"] = ns["_holding"]({"kind": "box", "id": "b"})
    with pytest.raises(ValueError, match="unmodelled"):
        ns["_other_held"](ep, "left")
    assert ns["_other_held"](ep, "right") is None                     # own arm's object is never an obstacle for itself


def test_accel_monitor_measures_and_flags_the_budget():
    from crossbot.datagen import held_spheres as HS
    m = HS.AccelMonitor(0.5); dt = 2 / 120
    for k in range(60):                                                # constant 0.3 m/s^2 along x
        t = k * dt; m.update(t, [0.5 * 0.3 * t * t, 0.0, 1.0], "carry")
    s = m.summary(); assert abs(s["peak_horizontal_smoothed_mps2"] - 0.3) < 1e-6 and s["spill_proxy_budget_valid"] is True
    m2 = HS.AccelMonitor(0.5)
    for k in range(60):
        t = k * dt; m2.update(t, [0.5 * 1.2 * t * t, 0.0, 1.0], "slide_in")
    s2 = m2.summary(); assert s2["spill_proxy_budget_valid"] is False and s2["phase_at_peak"] == "slide_in" and "not spill-safe" in s2["label"]
    m3 = HS.AccelMonitor(0.5); m3.update(0.0, [0, 0, 1]); m3.update(dt, [0, 0, 1]); m3.update(5.0, [1, 0, 1]); m3.update(5.0 + dt, [1, 0, 1])
    assert m3.summary()["peak_horizontal_raw_mps2"] == 0.0              # a gap (guard off) is never bridged
    assert "res[\"held_cup_accel\"] = ep.accel.summary()" in COLLECT and "self.accel.update(" in COLLECT
