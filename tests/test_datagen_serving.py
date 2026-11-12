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
