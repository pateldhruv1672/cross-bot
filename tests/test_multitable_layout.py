"""Multi-table layout helpers (crossbot/datagen/multitable.py) and the collect.py multi-table hooks. No Isaac."""
import ast, json, math
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
M = pytest.importorskip("crossbot.datagen.multitable")


def test_offsets_grid_unique_and_spaced():
    off = np.array(M.offsets(8))
    assert off.shape == (8, 3) and np.allclose(off[:, 2], 0)
    d = [np.linalg.norm(off[i, :2] - off[j, :2]) for i in range(8) for j in range(i + 1, 8)]
    assert min(d) >= 2.3                      # table 1.83 x 0.91 m + stand: no overlap between cells
    assert np.allclose(off[:, :2].mean(axis=0), 0)


def test_nominal_and_selected_layouts_pass_footprint():
    lays = json.loads((ROOT / "docs/assets/multitable/layouts_v1.json").read_text())["layouts"]
    assert lays[0]["pose"] == list(M.NOMINAL)
    assert len({tuple(l["pose"]) for l in lays}) == len(lays)
    for l in lays:
        g = M.table_geometry(*l["pose"])
        assert M.footprint_check(g)["ok"], l
        assert len(l["precheck"]["buttons_planned"]) == 6 and l["precheck"]["slot_planned_mix"]


def test_footprint_rejects_machine_off_table():
    g = M.table_geometry(-0.80, -0.036, 20.0)
    assert not M.footprint_check(g)["ok"]


def test_table_geometry_restores_env(monkeypatch):
    monkeypatch.delenv("CROSSBOT_MACHINE_POSE", raising=False)
    g = M.table_geometry(-0.65, -0.05, 10.0)
    import os
    assert "CROSSBOT_MACHINE_POSE" not in os.environ
    assert g["machine"]["pos"] == [-0.65, -0.05] and g["machine"]["facing"] == 10.0 and g["machine_override"]


def test_setup_sha_lf_ignores_crlf(tmp_path):
    raw = (ROOT / "setup.json").read_bytes().replace(b"\r\n", b"\n")
    p = tmp_path / "s.json"; p.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert M.setup_sha_lf(p) == M.setup_sha_lf(ROOT / "setup.json")


def test_collect_has_no_hardcoded_world_task_paths_and_yields_in_multi():
    src = (ROOT / "tools/datagen/collect.py").read_text()
    assert '"/World/Task' not in src and "f\"/World/Task" not in src
    tree = ast.parse(src)
    ep = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Episode")
    step = next(n for n in ep.body if isinstance(n, ast.FunctionDef) and n.name == "step")
    s = ast.unparse(step)
    assert "_MT_YIELD()" in s and "SimulationManager.step(steps=1)" in s and "if MULTI" in s


def test_right_side_layouts_mirror_roles_and_fixtures():
    lays = json.loads((ROOT / "docs/assets/multitable/layouts_right_v1.json").read_text())["layouts"]
    assert lays[0]["pose"] == list(M.NOMINAL_RIGHT)
    from crossbot.datagen import randomize
    for l in lays:
        g = M.table_geometry(*l["pose"])
        assert g["mirrored"] and g["tray_nominal"][0] < 0
        assert M.footprint_check(g)["ok"], l
        assert randomize.SceneSampler({"randomization": {}}, g).arm_a() == "right" == l["precheck"]["arm_a"]
    left = M.table_geometry(*M.NOMINAL)
    assert "mirrored" not in left and left["tray_nominal"][0] > 0


def test_mirrored_lid_regions_restore():
    from crossbot.datagen import randomize as R
    before = (R.LID_NEAR, R.LID_STAGING)
    with M.mirrored_lid_regions({"mirrored": {"machine_side": "right"}}):
        assert R.LID_NEAR["ang_deg"] == (180.0, 240.0) and R.LID_STAGING["x"][1] < 0
    assert (R.LID_NEAR, R.LID_STAGING) == before
    with M.mirrored_lid_regions({}):
        assert (R.LID_NEAR, R.LID_STAGING) == before
