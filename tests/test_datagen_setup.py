import json
from crossbot.datagen import randomize as R


def test_crossbot_setup_variant_is_used(tmp_path, monkeypatch):
    st = json.loads(R.setup_path().read_text())
    st["arms"]["left"]["base_xy"][0], st["arms"]["right"]["base_xy"][0] = -0.35, 0.35
    p = tmp_path / "setup_sep_0.70.json"; p.write_text(json.dumps(st))
    monkeypatch.setenv("CROSSBOT_SETUP", str(p))
    g = R.station_geometry()
    assert g["arm_bases"]["left"][0] == -0.35 and g["arm_bases"]["right"][0] == 0.35
    fp = R.setup_fingerprint()
    assert fp["setup_file"] == str(p) and fp["base_separation_m"] == 0.7
    monkeypatch.delenv("CROSSBOT_SETUP")
    assert R.setup_path().name == "setup.json"
