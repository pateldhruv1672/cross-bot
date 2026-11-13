"""D00864 size variants (configs/assets/d00864_s0XX.json): scaling math, scale-aware objects/grasp/lid/sphere models and
the recorder hooks. Pure python; no Isaac, no cuRobo."""
import ast, json, math
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
O = pytest.importorskip("crossbot.datagen.objects")
from crossbot.datagen import held_spheres as HS, lid as LIDM, fill as FILL

REF = O.asset_config("D00864")


@pytest.mark.parametrize("s", O.ASSET_SCALES)
def test_scaled_config_geometry_mass_and_rules(s):
    c = O.asset_config("D00864", s)
    assert c["scale"] == s and c["config_file"].endswith(f"d00864_{O.scale_tag(s)}.json")
    for k in ("h", "top_d", "bottom_d", "cone_b"):            # re-measured on the scaled surface: within 0.5 % of s x 1.00x
        assert c["cup"][k] == pytest.approx(s * REF["cup"][k], rel=5e-3), k
    assert c["cup"]["cone_k"] == pytest.approx(REF["cup"]["cone_k"], rel=5e-3)      # uniform scale keeps the taper
    assert c["cup"]["sleeve_thickness_m"] == pytest.approx(s * REF["cup"]["sleeve_thickness_m"], rel=0.02)   # scanned: scales
    assert c["interior"]["wall_thickness_m"] == REF["interior"]["wall_thickness_m"]                      # assumed: physical
    head = c["interior"]["brim_z_m"] - c["interior"]["full_level_z_m"]
    assert head == pytest.approx(0.010 * s, abs=1e-9)                                                    # headspace rule
    v = c["interior"]["usable_full_volume_ml"]; v1 = REF["interior"]["usable_full_volume_ml"]
    assert 0.93 * s ** 3 * v1 < v < 1.0 * s ** 3 * v1          # ~s^3, slightly less (fixed wall eats a larger share)
    # shell mass: 1.00x areal density x scaled area -> ~s^2 (synthetic inner wall uses the physical wall offset)
    assert c["cup_shell"]["mass_kg"] == pytest.approx(s ** 2 * REF["cup_shell"]["mass_kg"], rel=0.02)
    assert c["lid"]["mass_kg"] == pytest.approx(s ** 2 * REF["lid"]["mass_kg"], rel=0.02)
    full = c["fill_variants"]["full"]
    assert full["payload_mass_kg"] == pytest.approx(c["cup_shell"]["mass_kg"] + full["volume_ml"] * 1e-3, rel=1e-6)   # 1000 kg/m3
    assert c["fill_variants"]["half"]["volume_ml"] == pytest.approx(0.5 * full["volume_ml"], rel=1e-3)
    # spill proxy angle is (nearly) scale invariant under the scaled headspace rule
    assert FILL.brim_proxy_deg(c, 1.0) == pytest.approx(FILL.brim_proxy_deg(REF, 1.0), abs=0.2)
    assert c["lid"]["flange_bottom_z_m"] == pytest.approx(s * REF["lid"]["flange_bottom_z_m"], rel=5e-3)
    clr = c["lid"]["radial_clearance_flange_to_bead_m"]; assert clr and 0.0004 < min(clr.values()) < max(clr.values()) < 0.0013


def test_unknown_scale_fails_closed():
    with pytest.raises(FileNotFoundError):
        O.asset_config("D00864", 0.6)


def test_sizes_are_distinct_and_ordered():
    hs = [O.asset_config("D00864", s)["cup"]["h"] for s in O.ASSET_SCALES] + [REF["cup"]["h"]]
    assert hs == sorted(hs) and len(set(hs)) == len(hs)
    shas = {O.asset_config("D00864", s)["derived"]["outputs_sha256"]["D00864_cup_open.usd"] for s in O.ASSET_SCALES}
    assert len(shas) == 4


def _cup_obj():
    o = O.sample_instance(np.random.default_rng(0), "d00864_cup", "target").to_dict(); o["pos"] = [0.1, -0.1, 0.9]
    return O.set_fill(o, "full")


def test_set_scale_updates_asset_dims_grasp_mass_and_keeps_pose_and_fill():
    o = _cup_obj(); pos = list(o["pos"]); g1 = dict(o["grasp"])
    O.set_scale(o, 0.75); c = O.asset_config("D00864", 0.75)
    assert o["pos"] == pos and o["asset"]["scale"] == 0.75 and o["asset"]["fill"] == "full"
    assert o["dims"]["h"] == c["cup"]["h"] and o["mass"] == c["fill_variants"]["full"]["payload_mass_kg"]
    assert o["asset"]["derived_usd_sha256"] == c["derived"]["outputs_sha256"]["D00864_cup_open.usd"]
    assert "_s075/" in o["asset"]["usd"]
    assert o["grasp"]["z"] == pytest.approx(0.75 * g1["z"]) and o["grasp"]["width"] < g1["width"]
    O.set_fill(o, "empty"); assert o["asset"]["scale"] == 0.75 and o["asset"]["fill"] == "empty"
    lid = O.sample_instance(np.random.default_rng(1), "d00864_lid", "lid").to_dict(); O.set_scale(lid, 0.8)
    cl = O.asset_config("D00864", 0.8)
    assert lid["asset"]["frame_base_z"] == cl["lid"]["flange_bottom_z_m"] and lid["mass"] == cl["lid"]["mass_kg"]
    assert lid["grasp"]["width"] == pytest.approx(0.8 * O.grasp_spec("lid_asset", {})["width"])
    assert "s080" in lid["asset"]["lid_model"]


def test_scale_1_is_unchanged():
    o = _cup_obj(); before = json.dumps(o, sort_keys=True, default=str)
    assert O.asset_block("d00864_cup", "full")["scale"] == 1.0
    assert O.grasp_spec("cup_asset", {}) == O.grasp_spec("cup_asset", {}, None)
    assert LIDM.choose_lid_grasp() == LIDM.choose_lid_grasp(LIDM.LID) == LIDM.choose_lid_grasp(LIDM.lid_dims(1.0))
    assert json.dumps(o, sort_keys=True, default=str) == before


@pytest.mark.parametrize("s", O.ASSET_SCALES)
def test_held_models_regenerated_from_scaled_profile(s):
    c = O.asset_config("D00864", s); lay = HS.scaled_layout(HS.LAYOUT_32, s)
    assert {k: v for k, v in lay.items() if k.startswith("n_")} == {k: v for k, v in HS.LAYOUT_32.items() if k.startswith("n_")}
    S = HS.cup_spheres(c, lay); S1 = HS.cup_spheres(REF, HS.LAYOUT_32)
    assert S.shape == S1.shape == (30, 4) and not np.allclose(S, S1)          # never the 1.00x spheres
    m = HS.cover_metrics(c, S); m1 = HS.cover_metrics(REF, S1)
    assert m["uncovered_max_m"] < HS.UNCOVERED_BUDGET_M and m["uncovered_max_m"] <= m1["uncovered_max_m"] + 1e-6
    assert m["over_top_m"] == pytest.approx(s * m1["over_top_m"], rel=0.02)
    L = HS.lid_spheres(c["lid"]["flange_bottom_z_m"], HS.scaled_layout(HS.LID_LAYOUT, s, HS.LID_LAYOUT_LENGTH_KEYS))
    assert len(L) == 32 and (L[:, 2] - L[:, 3]).min() >= c["lid"]["flange_bottom_z_m"] - 1e-9


@pytest.mark.parametrize("s", O.ASSET_SCALES)
def test_lid_grasp_choice_valid_at_every_size(s):
    r = LIDM.choose_lid_grasp(LIDM.lid_dims(s)); assert r["choice"] == "dome"
    o = r["options"]["dome"]; assert o["vertical_margin_m"] > 0.0005 and o["lateral_margin_m"] > 0.002
    assert O.asset_config("D00864", s)["lid_grip"] == pytest.approx(LIDM.lid_dims(s))


def test_recorder_installs_every_size_global_the_collector_defines():
    col = ast.parse((ROOT / "tools/datagen/collect.py").read_text())
    top = {t.id for n in col.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    drv = (ROOT / "tools/datagen/multitable.py").read_text()
    names = ("ACFG", "HELD_LAYOUT", "LID_FRAME_BASE", "LIDDED_H", "LID_GRIP", "LID_SPHERE_LAYOUT", "LID_SEAT_PLANE_Z")
    assert set(names) <= top
    for n in names:
        assert f'"{n}"' in drv.split("def size_context")[1].split("def install")[0] or n in drv.split("SIZE_DEFAULTS =")[1].split("\\n")[0]
    for k in ("cup_usd_sha256", "lid_usd_sha256", "fill_volume_ml", "payload_mass_kg", "payload_com_m", "principal_inertia", "lid_model",
              "matched_seed_group", "baseline_1x", "held_cup_layout", "held_lid_layout"):
        assert f'"{k}"' in drv


def test_plans_are_balanced_and_matched():
    for f in ("left_b100.json", "right_b101.json"):
        p = json.loads((ROOT / "docs/assets/cup_sizes/plans" / f).read_text()); groups = {}
        for t in p["tables"]:
            assert t["task"] == "cup_place"
            groups.setdefault(t["group"], []).append(t)
        assert len(p["tables"]) == 8 and len(groups) == 2
        for g in groups.values():
            assert sorted(t["scale"] for t in g) == list(O.ASSET_SCALES)
            assert len({(t["layout"], t["variant"], t["index"], t["fill"]) for t in g}) == 1 and g[0]["baseline"]["episode"]
