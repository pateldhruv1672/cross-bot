"""Pure checks for the SimReady alternative-cup candidate config (no Isaac, no pxr)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return json.loads((ROOT / "configs/assets/d00512.json").read_text())


def test_d00512_pinned_source_and_licence():
    c = _cfg()
    assert c["repo"] == "PalatialSim/palatial-nv-asset-library"
    assert c["revision"] == "69a87329036cec0440403351c12230970c4e67d8"
    assert c["license"] == "CC-BY-4.0" and "Palatial" in c["attribution"]
    assert len(c["source_usd_sha256"]) == 64
    assert c["status"].startswith("candidate-unvalidated")


def test_d00512_fits_gripper_and_station_rules():
    c = _cfg(); m = json.loads((ROOT / "docs/assets/cup_alternatives/measurements.json").read_text())
    d = m["candidates"]["D00512"]
    assert d["measured"]["open_top"] is True
    assert d["measured"]["side_grasp"]["max_width_in_band_m"] <= 0.084 - 0.012      # objects.GRIPPER_MAX_OPEN_M - 12 mm
    assert d["measured"]["side_grasp"]["finger_top_above_rim_m"] == 0.0
    assert d["station_fit_estimates"]["vertical_slide_margin_mm_est"] > 1.6           # > D00864 1.00x reported margin


def test_d00512_fill_variants_consistent():
    c = _cfg(); fv = c["fill_variants"]
    assert abs(fv["empty"]["payload_mass_kg"] - c["provider_physics"]["mass_kg"]) < 1e-6
    assert fv["empty"]["payload_mass_kg"] < fv["half"]["payload_mass_kg"] < fv["full"]["payload_mass_kg"]
    assert abs(fv["full"]["volume_ml"] - c["usable_full_volume_ml"]) < 1.0
    assert abs(fv["full"]["headspace_below_brim_m"] - 0.010) < 0.001


def test_d00512_only_reachable_by_explicit_swap():
    """V1 (coordinator-approved 16:42 PT): D00512 is an ASSET family for explicit --cup-family swaps only. It is not a
    sampler family and not in any task's object list, so it can never be drawn into or pooled with D00864 episodes."""
    from crossbot.datagen import objects as OBJ, config
    assert OBJ.ASSET_FAMILIES["d00512_cup"] == ("D00512", "cup") and "d00512_cup" not in OBJ.FAMILIES
    c = config.load()
    assert all("d00512" not in str(t.get("objects", [])).lower() for t in c["tasks"].values())


def test_d00512_fill_principal_axes_reproduce_tensor():
    import numpy as np
    for name, fv in _cfg()["fill_variants"].items():
        w, x, y, z = fv["principal_axes_wxyz"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        I = R @ np.diag(fv["principal_inertia"]) @ R.T
        assert np.allclose(I, np.array(fv["inertia_about_com"]), atol=1e-9), name


def test_v0_script_compiles():
    import py_compile
    py_compile.compile(str(ROOT / "tools/assets/cup_alternative_v0.py"), doraise=True)
