"""crossbot.datagen.fill: brew-time quasi-static payload matches the baked USD variants."""
import numpy as np
from crossbot.datagen import fill as FL
from crossbot.datagen.objects import asset_config

CFG = asset_config("D00864")


def _close(a, b, tol):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


def test_payload_matches_baked_variants():
    for name, f in (("empty", 0.0), ("half", 0.5), ("full", 1.0)):
        p = FL.payload(CFG, f); v = CFG["fill_variants"][name]
        assert abs(p["mass_kg"] - v["payload_mass_kg"]) < 2e-5, name
        assert _close(p["com_m"], v["payload_com_m"], 2e-5), name
        assert _close(sorted(p["principal_inertia"]), sorted(v["principal_inertia"]), 2e-7), name
        assert abs(p["volume_ml"] - v["volume_ml"]) < 0.2, name


def test_level_is_volume_not_height_on_the_taper():
    i = CFG["interior"]; half = FL.level_for_fraction(CFG, 0.5)
    assert abs(half - i["half_level_z_m"]) < 2e-4
    assert half > 0.5 * (i["floor_z_m"] + i["full_level_z_m"])     # narrower at the bottom: half volume above half height


def test_monotone_rise_and_brew_ramp():
    fr = [FL.brew_fraction(t, 20.0, 1.0) for t in np.linspace(-1, 25, 27)]
    assert fr[0] == 0.0 and fr[-1] == 1.0 and all(b >= a for a, b in zip(fr, fr[1:]))
    ms = [FL.payload(CFG, f)["mass_kg"] for f in np.linspace(0, 1, 11)]
    assert all(b > a for a, b in zip(ms, ms[1:]))
    lv = [FL.payload(CFG, f)["level_z_m"] for f in np.linspace(0.1, 1, 10)]
    assert all(b > a for a, b in zip(lv, lv[1:])) and lv[-1] <= CFG["interior"]["full_level_z_m"] + 1e-9


def test_visual_level_index():
    assert FL.visual_level_index(0.0) is None and FL.visual_level_index(0.049) is None
    assert FL.visual_level_index(0.05) == 0 and FL.visual_level_index(1.0) == FL.LEVEL_STEPS - 1
    assert FL.visual_level_index(0.5) == 9


def test_cup_under_spout_gate():
    assert FL.cup_under_spout([0.10, 0.20, 0.943], 2.0, [0.105, 0.21], 0.9426)
    assert not FL.cup_under_spout([0.10, 0.20, 0.943], 2.0, [0.13, 0.21], 0.9426)      # 30 mm off
    assert not FL.cup_under_spout([0.10, 0.20, 0.943], 30.0, [0.10, 0.20], 0.9426)     # tipped
    assert not FL.cup_under_spout([0.10, 0.20, 0.99], 1.0, [0.10, 0.20], 0.9426)       # still held above the tray
