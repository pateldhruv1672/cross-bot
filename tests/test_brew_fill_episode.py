"""Episode.set_fill / update_brew_fill (tools/datagen/collect.py, extracted by AST) on a real pxr stage referencing the derived
D00864 cup ('dynamic' variant): payload mass properties and the visible level follow the brew; nothing fills when the cup
is not under the outlet. Skips when the pinned asset cache is not present."""
import ast, types
from pathlib import Path
import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics
from crossbot.datagen import fill as FILL, success, machine as MCH
from crossbot.datagen.objects import asset_config

ACFG = asset_config("D00864")
CUP_USD = Path(ACFG["cache_dir"]) / ACFG["derived"]["cup"]
pytestmark = pytest.mark.skipif(not CUP_USD.exists(), reason="pinned D00864 asset cache not present")
SRC = (Path(__file__).resolve().parents[1] / "tools/datagen/collect.py").read_text()


def _methods():
    tree = ast.parse(SRC)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Episode")
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("set_fill", "update_brew_fill")]
    consts = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BREW_TARGET_FRACTION" for t in n.targets)]
    return fns, consts


def _episode(stage, spout_xy):
    fns, consts = _methods(); ns = {"np": np, "FILL": FILL, "ACFG": ACFG, "success": success, "stage": stage, "PHYS_HZ": 120}
    exec(compile(ast.Module(body=consts + fns, type_ignores=[]), "collect.py", "exec"), ns)
    ep = types.SimpleNamespace(obj_path="/World/cup", fill_fraction=0.0, fill_ml=0.0, fill_source="sim_payload_variant", fill_level_shown=None,
                               brew_log=[], k=0, panel=MCH.ButtonPanel(MCH.MachineState(power=True)),
                               sc={"goal": {"spout": {"xy": spout_xy, "z_base": 0.9426}}})
    ep.set_fill = types.MethodType(ns["set_fill"], ep); ep.update_brew_fill = types.MethodType(ns["update_brew_fill"], ep)
    return ep, ns["BREW_TARGET_FRACTION"]


def _stage():
    st = Usd.Stage.CreateInMemory(); p = st.DefinePrim("/World/cup", "Xform"); p.GetReferences().AddReference(str(CUP_USD))
    p.GetVariantSets().GetVariantSet("fill").SetVariantSelection("dynamic"); return st, p


def _visible(st):
    return [i for i in range(FILL.LEVEL_STEPS) if UsdGeom.Imageable(st.GetPrimAtPath(f"/World/cup/liquid_levels/level_{i:02d}")).ComputeVisibility() != "invisible"]


def test_brew_ramp_updates_payload_and_level():
    st, p = _stage(); ep, target = _episode(st, [0.0, 0.0])
    assert _visible(st) == [] and abs(UsdPhysics.MassAPI(p).GetMassAttr().Get() - ACFG["fill_variants"]["empty"]["payload_mass_kg"]) < 1e-9
    ep.panel.state.brewing, ep.panel.state.t_busy_until = "one_cup", MCH.BREW_S["one_cup"]       # brew started at t = 0
    pose = {"pos": [0.0, 0.0, 0.9426], "quat": [1, 0, 0, 0]}; masses = []
    for k in range(0, int(21 * 120), 8):
        ep.k = k; ep.update_brew_fill(pose); masses.append(UsdPhysics.MassAPI(p).GetMassAttr().Get())
        if k >= MCH.BREW_S["one_cup"] * 120:
            ep.panel.state.brewing = None
    assert all(b >= a - 1e-12 for a, b in zip(masses, masses[1:]))
    full = ACFG["fill_variants"]["full"]
    assert abs(masses[-1] - full["payload_mass_kg"]) < 2e-5 and abs(ep.fill_ml - full["volume_ml"]) < 0.2
    assert ep.fill_source == "sim_payload_brew_ramp" and _visible(st) == [FILL.LEVEL_STEPS - 1]
    com = UsdPhysics.MassAPI(p).GetCenterOfMassAttr().Get()
    assert np.allclose(list(com), full["payload_com_m"], atol=2e-5)


def test_mid_brew_level_and_no_fill_when_cup_not_under_outlet():
    st, p = _stage(); ep, _ = _episode(st, [0.0, 0.0])
    ep.panel.state.brewing, ep.panel.state.t_busy_until = "one_cup", MCH.BREW_S["one_cup"]
    ep.k = int(10 * 120); ep.update_brew_fill({"pos": [0.0, 0.0, 0.9426], "quat": [1, 0, 0, 0]})
    assert abs(ep.fill_fraction - 0.5) < 0.01 and _visible(st) == [FILL.visual_level_index(ep.fill_fraction)]
    st2, p2 = _stage(); ep2, _ = _episode(st2, [0.0, 0.0])
    ep2.panel.state.brewing, ep2.panel.state.t_busy_until = "one_cup", MCH.BREW_S["one_cup"]
    ep2.k = int(10 * 120); ep2.update_brew_fill({"pos": [0.05, 0.0, 0.9426], "quat": [1, 0, 0, 0]})   # 50 mm off the outlet
    assert ep2.fill_fraction == 0.0 and _visible(st2) == [] and ep2.brew_log[-1]["event"] == "cup_not_under_spout"
