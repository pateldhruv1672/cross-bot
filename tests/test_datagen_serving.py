"""Serving-chain sampler and diagonal spout approach (pure numpy, no Isaac)."""
import math
import numpy as np
from crossbot.datagen import config, randomize, world as W


def _jobs(cfg, variant, n=12):
    return [j for j in config.jobs(cfg) if j.task == "cup_place" and j.variant == variant][:n]


def test_handover_spot_is_sampled_for_serving_chain_scenes():
    """The canonical handover spot sits outside the WORK band; it used to be dropped on almost every seed."""
    cfg = config.load(); S = randomize.SceneSampler(cfg)
    nominal = np.asarray(S.geo["handover_spot"][:2], float)
    for v in ("spout_to_handover", "make_coffee", "table_to_spout"):
        scs = [S.sample(j) for j in _jobs(cfg, v)]
        ok = [sc for sc in scs if "error" not in sc]
        assert len(ok) >= 0.8 * len(scs), (v, [sc.get("error") for sc in scs])
        for sc in ok:
            hs = sc["fixtures"].get("handover_spot")
            assert hs is not None, v
            assert np.linalg.norm(np.asarray(hs["pos"][:2]) - nominal) <= 0.04 * math.sqrt(2) + 1e-9
    mk = [S.sample(j) for j in _jobs(cfg, "make_coffee")]
    for sc in mk:
        if "error" in sc:
            continue
        assert sc["goal"]["chain"][0] == "to_spout" and "spout" in sc["goal"]
        assert np.allclose(sc["goal"]["xy"], sc["fixtures"]["handover_spot"]["pos"][:2])


def test_make_coffee_starts_with_machine_on():
    cfg = config.load()
    assert cfg["tasks"]["cup_place"]["variants"]["make_coffee"]["machine_state"] == {"power": True}


def test_spout_approach_is_diagonal_and_comes_from_the_arm_side():
    cfg = config.load(); S = randomize.SceneSampler(cfg); g = S.geo
    side = S.arm_a(); spout = g["machine"]["features"]["cup_place"][:2]
    fy = math.radians(g["machine"]["facing"]); into = -np.array([math.cos(fy), math.sin(fy), 0.0])
    for mix in W.SPOUT_MIXES:
        d = W.spout_approach_dir(g["machine"], g["arm_bases"][side], spout, mix)
        assert abs(np.linalg.norm(d) - 1) < 1e-9 and abs(d[2]) < 1e-12
        ang = math.degrees(math.acos(float(d @ into)))
        assert 20 <= ang <= 60, ang                       # never straight in (portafilter handle), never sideways
        # the slide starts on the arm's side of the slot: pre-slot point is closer to the arm base than the slot
        pre = np.asarray(spout, float) - 0.13 * d[:2]
        assert np.linalg.norm(pre - g["arm_bases"][side]) < np.linalg.norm(np.asarray(spout) - g["arm_bases"][side])
    d0 = W.spout_approach_dir(g["machine"], g["arm_bases"][side], spout, (0.8, 0.6))
    # #60 check_station_reach diagonal for this layout: front * 0.8 + (0, -0.6)
    ref = np.array([into[0] * 0.8, into[1] * 0.8 - 0.6, 0.0]); ref /= np.linalg.norm(ref)
    assert np.allclose(d0, ref, atol=1e-9)


def test_asset_cup_scenes_carry_pinned_provenance_and_fill():
    from crossbot.datagen import objects as O
    cfg = config.load(); S = randomize.SceneSampler(cfg)
    for v, fill in (("table_to_spout", "empty"), ("handover_to_tray", "full")):
        sc = S.sample(_jobs(cfg, v, 1)[0]); o = sc["objects"][0]
        assert o["family"] == "d00864_cup" and o["asset"]["revision"] == "69a87329036cec0440403351c12230970c4e67d8"
        assert o["asset"]["fill"] == fill and abs(o["mass"] - o["asset"]["payload_mass_kg"]) < 1e-12
        assert o["dims"]["h"] == 0.1002                      # scanned asset: never scaled
    o = dict(sc["objects"][0]); O.set_fill(o, "half")
    assert abs(o["asset"]["liquid_volume_ml"] - 0.5 * O.asset_config("D00864")["fill_variants"]["full"]["volume_ml"]) < 0.1


def test_lid_is_staged_separately_and_never_a_distractor():
    cfg = config.load(); S = randomize.SceneSampler(cfg)
    for j in _jobs(cfg, "handover_to_tray", 6):
        sc = S.sample(j)
        if "error" in sc:
            continue
        lids = [o for o in sc["objects"] if o["family"] == "d00864_lid"]
        assert len(lids) == 1 and lids[0]["role"] == "lid" and sc["lid"]["initial_state"] == "staged_on_table"
        assert lids[0]["asset"]["frame_base_z"] > 0.09
        assert all(o["role"] != "distractor" or o["family"] not in ("d00864_cup", "d00864_lid") for o in sc["objects"])


def test_lid_is_staged_near_the_handover_spot_off_the_cup_path():
    import math
    cfg = config.load(); S = randomize.SceneSampler(cfg); n = 0
    for j in _jobs(cfg, "handover_to_tray", 12):
        sc = S.sample(j)
        if "error" in sc:
            continue
        n += 1
        lid = [o for o in sc["objects"] if o["role"] == "lid"][0]; hs = np.asarray(sc["fixtures"]["handover_spot"]["pos"][:2])
        d = np.asarray(lid["pos"][:2]) - hs; r = float(np.linalg.norm(d)); ang = math.degrees(math.atan2(d[1], d[0]))
        assert randomize.LID_NEAR["r"][0] - 1e-9 <= r <= randomize.LID_NEAR["r"][1] + 1e-9
        assert randomize.LID_NEAR["ang_deg"][0] - 1e-6 <= ang <= randomize.LID_NEAR["ang_deg"][1] + 1e-6   # +x side: not toward the spout
        assert r >= 0.0376 + 0.0406 + 0.02
    assert n >= 6
