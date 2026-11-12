"""S6 (persistent tracks vs stateless re-detection; containment) and the E3 metrics. Deterministic synthetic fixtures
(ray-cast boxes, crossbot.experiments.e3_object_memory); no SAM 3, simulator or Neo4j needed."""
import json
import os

import numpy as np
import pytest

from crossbot.experiments import e3_object_memory as E3
from crossbot.perception import AssociationConfig, Detection2D, ObjectAssociator, PerceptionPipeline, PipelineConfig, RGBDFrame
from crossbot.perception.types import ObjectObservation


def obs(concept, xyz, t, sigma=0.01, sensor="cam", oid=None):
    S = np.eye(3) * sigma ** 2
    return ObjectObservation(oid or f"o_{concept}_{t}_{xyz[0]}", "r", sensor, t, "sim", "world", "f", concept, 0.9, (0, 0, 1, 1),
                             None, None, tuple(xyz), tuple(map(tuple, S)), (0.05, 0.05, 0.05), False, 100, 100, 100, 1.0, 1.0, (), True)


# ------------------------------------------------------------------------------------------------- configurations
def test_defaults_are_main_behaviour():
    c = AssociationConfig()
    assert c.tracking == "persistent" and c.containment is False and c.process_noise_m_s == 0.0
    a = ObjectAssociator()
    a.associate(obs("cup", (0, 0, 0.9), 1.0))
    a.begin_frame(5.0)                      # persistent: no-op
    assert len(a.entities) == 1 and list(a.entities)[0].endswith("_0001")


def test_invalid_tracking_mode_rejected():
    with pytest.raises(ValueError):
        ObjectAssociator(AssociationConfig(tracking="sometimes"))


def test_stateless_keeps_only_the_current_instant_with_rank_ids():
    a = ObjectAssociator(AssociationConfig(tracking="stateless"))
    a.begin_frame(1.0)
    r1 = a.associate(obs("cup", (0, 0, 0.9), 1.0)); r2 = a.associate(obs("cup", (0.5, 0, 0.9), 1.0))
    assert (r1.entity_id, r2.entity_id) == ("ent_cup_s00", "ent_cup_s01")
    a.begin_frame(1.0)                      # second camera of the same instant: kept (fused across cameras)
    assert a.associate(obs("cup", (0, 0, 0.9), 1.0, sensor="cam2")).decision == "matched"
    a.begin_frame(1.2)                      # next instant: memory is gone
    assert a.entities == {} and a.query(None, 1.2, include_stale=True) == []
    r = a.associate(obs("cup", (0.5, 0, 0.9), 1.2))
    assert r.decision == "new" and r.entity_id == "ent_cup_s00"     # "the cup" now refers to the other object


def test_stateless_window_groups_close_stamps():
    a = ObjectAssociator(AssociationConfig(tracking="stateless", stateless_window_s=0.05))
    a.begin_frame(1.0); a.associate(obs("cup", (0, 0, 0.9), 1.0))
    a.begin_frame(1.03)
    assert len(a.entities) == 1
    a.begin_frame(1.2)
    assert a.entities == {}


def test_containment_is_ignored_in_stateless_mode():
    a = ObjectAssociator(AssociationConfig(tracking="stateless", containment=True, container_concepts=("grey cover",)))
    assert a.containment_on is False


# ------------------------------------------------------------------------------------------------- synthetic episodes
def test_same_seed_gives_identical_inputs_across_conditions():
    outs = [E3.run_synthetic_episode("cover_carry", 3, c, keep_records=True) for c in E3.CONDITIONS]
    ndet = [[r["n_det"] for r in o["records"]] for o in outs]
    gts = [[[g["pos"] for g in r["gt"]] for r in o["records"]] for o in outs]
    assert all(n == ndet[0] for n in ndet) and all(g == gts[0] for g in gts)


def test_containment_edge_instead_of_missing_and_release_keeps_identity():
    o = E3.run_synthetic_episode("cover_carry", 0, "persistent+containment+motion", keep_records=True)
    ev = o["events"]
    assert ev.get("contained", 0) >= 1 and ev.get("released", 0) >= 1
    contained = [r for r in o["records"] if any(g["gid"] == "red" and g["state"] == "contained" for g in r["gt"])]
    assert contained
    # while hidden under the moving cover, memory reports the cube at the cover (containment-inferred), within 5 cm
    pra = [x for x in o["score"]["pra_rows"] if x["gid"] == "red" and x["state"] == "contained"]
    assert np.mean([x["correct"] for x in pra]) >= 0.9
    assert o["score"]["final_memory_success"] is True


def test_without_containment_a_carried_cube_is_lost_while_hidden():
    o = E3.run_synthetic_episode("cover_carry", 0, "persistent+motion")
    pra = [x for x in o["score"]["pra_rows"] if x["gid"] == "red" and x["state"] == "contained" and x["displaced"]]
    assert pra and np.mean([x["correct"] for x in pra]) < 0.5
    assert "contained" not in o["events"]


def test_static_fusion_loses_identity_of_a_moving_object_process_noise_keeps_it():
    """Regression for the finding behind the diagnostic conditions: main's static per-sensor fusion lags a moving object."""
    s0 = E3.run_synthetic_episode("visible_move", 0, "persistent")["score"]
    s1 = E3.run_synthetic_episode("visible_move", 0, "persistent+motion")["score"]
    assert s0["idsw"] > 0 and s1["idsw"] == 0


def test_stateless_has_no_memory_of_hidden_objects():
    o = E3.run_synthetic_episode("away_relocate", 0, "stateless")
    hidden = [x for x in o["score"]["pra_rows"] if x["state"] != "visible"]
    assert hidden and not any(x["correct"] for x in hidden)
    p = E3.run_synthetic_episode("away_relocate", 0, "persistent")
    assert np.mean([x["correct"] for x in p["score"]["pra_rows"] if x["state"] != "visible"]) == 1.0


def test_query_reports_inferred_and_observed_positions_separately():
    o = E3.run_synthetic_episode("cover_carry", 0, "persistent+containment+motion", keep_records=True)
    rows = [m for r in o["records"] for m in r["mem"] if m["location_source"] == "containment"]
    assert rows and all(m["status"] == "contained" for m in rows)


# ------------------------------------------------------------------------------------------------- metrics
def _rec(t, gts, mems, res=None):
    return {"t": t, "gt": [{"gid": g, "concept": "cup", "pos": [x, 0, 0.9], "state": st, "displaced": False} for g, x, st in gts],
            "mem": [{"entity_id": e, "concept": "cup", "position_m": [x, 0, 0.9]} for e, x in mems], "resolve": res or {}}


def test_score_counts_id_switch_and_pra_binding():
    recs = [_rec(0, [("A", 0.0, "visible")], [("e1", 0.0)]),
            _rec(1, [("A", 0.0, "visible")], [("e2", 0.01)], {"e1": None, "e2": "e2"}),     # new id for the same object
            _rec(2, [("A", 0.0, "occluded")], [("e2", 0.01)], {"e1": None, "e2": "e2"})]
    s = E3.score_episode(recs)
    assert s["idsw"] == 1
    # referent bound to e1 (first match); e1 is gone afterwards -> PRA correct only at t=0
    assert [r["correct"] for r in s["pra_rows"]] == [True, False, False]


def test_merge_is_not_an_id_switch_and_keeps_referent():
    recs = [_rec(0, [("A", 0.0, "visible")], [("e1", 0.0)]),
            _rec(1, [("A", 0.0, "visible")], [("e1", 0.0)], {"e1": "e1"}),
            _rec(2, [("A", 0.0, "out_of_view")], [("e0", 0.02)], {"e1": "e0", "e0": "e0"})]   # e1 merged into e0
    s = E3.score_episode(recs)
    assert s["idsw"] == 0 and all(r["correct"] for r in s["pra_rows"])


def test_pra_tolerance_and_unintroduced_objects():
    recs = [_rec(0, [("A", 0.0, "occluded")], [("e1", 0.0)]),                      # never seen: not introduced, not scored
            _rec(1, [("A", 0.0, "visible")], [("e1", 0.04)]),
            _rec(2, [("A", 0.0, "visible")], [("e1", 0.06)], {"e1": "e1"})]
    s = E3.score_episode(recs)
    assert s["fp"] == 1 and [r["correct"] for r in s["pra_rows"]] == [True, False]
    agg = E3.aggregate([s])
    assert agg["pra"]["n"] == 2 and agg["pra"]["acc"] == 0.5


def test_bootstrap_diff_paired():
    a = [{"v": 0.0}] * 10; b = [{"v": 1.0}] * 10
    d = E3.bootstrap_diff(a, b, key=lambda x: x["v"])
    assert d["mean_diff"] == 1.0 and d["ci95"] == [1.0, 1.0]


# ------------------------------------------------------------------------------------------------- memory bridge
def test_bridge_forwards_containment_as_inside_fact_and_closes_it():
    from crossbot.memory.graph import MemoryGraph
    from crossbot.perception.memory_bridge import forward_containment
    a = ObjectAssociator(AssociationConfig(containment=True, container_concepts=("grey cover",)))
    g = MemoryGraph()
    for eid in ("cube1", "cover1"):
        g.add_entity(eid, "object", eid, [], {}, 0.0)
    a.events += [{"t": 1.0, "kind": "contained", "entity_id": "cube1", "container": "cover1", "planar_dist_m": 0.01, "evidence": "x"}]
    st = {}
    out = forward_containment(g, a, st, 1.0, robot="xarm")
    assert out and g.current("cube1", "inside").obj == "cover1"
    a.events += [{"t": 2.0, "kind": "released", "entity_id": "cube1", "container": "cover1", "evidence": "y"}]
    forward_containment(g, a, st, 2.0, robot="xarm")
    assert g.current("cube1", "inside") is None and g.history("cube1", "inside")[0].valid_to == 2.0


def test_bridge_keeps_unknown_entities_pending():
    from crossbot.memory.graph import MemoryGraph
    from crossbot.perception.memory_bridge import forward_containment
    a = ObjectAssociator(AssociationConfig(containment=True, container_concepts=("grey cover",)))
    a.events.append({"t": 1.0, "kind": "contained", "entity_id": "cubeX", "container": "coverX", "evidence": ""})
    st = {}
    assert forward_containment(MemoryGraph(), a, st, 1.0) == [] and len(st["pending_containment"]) == 1


# ------------------------------------------------------------------------------------------------- adapter + recorded tool
def test_episode_adapter_reads_sensor_data_only(tmp_path):
    from crossbot.perception.adapters.recordings import iter_episode_frames
    ep = tmp_path / "ep"; (ep / "frames").mkdir(parents=True)
    K = {"fx": 100.0, "fy": 100.0, "cx": 40.0, "cy": 30.0}
    json.dump({"episode": "x", "cameras": {"bird_eye": {"K_color": K, "size": [80, 60]}}}, open(ep / "meta.json", "w"))
    T = np.eye(4).tolist()
    with open(ep / "steps.jsonl", "w") as f:
        for i in range(4):
            f.write(json.dumps({"i": i, "t_sim": 0.1 * i, "T_world_cam": {"bird_eye": T}, "object_pose": {"pos": [9, 9, 9]}}) + "\n")
            np.savez(ep / "frames" / f"{i:06d}.npz", bird_eye_rgb=np.zeros((60, 80, 3), np.uint8),
                     bird_eye_aligned_mm=np.full((60, 80), 1000, np.uint16))
    got = list(iter_episode_frames(str(ep), ("bird_eye", "left_wrist"), stride=2))
    assert [g[0].source["idx"] for g in got] == [0, 2]
    f0 = got[0][0]
    assert f0.intrinsics.width == 80 and abs(float(f0.depth_m[0, 0]) - 1.0) < 1e-6 and "object_pose" not in json.dumps(f0.source)


def test_recorded_gt_reference_point_uses_wxyz_quaternion():
    import importlib.util
    spec = importlib.util.spec_from_file_location("e3r", os.path.join(os.path.dirname(__file__), "..", "tools", "experiments", "e3_recorded.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    plan = {"gt": [{"gid": "lid", "key": "lid", "concept": "cup lid", "ref_height_m": 0.1}]}
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)        # 90 deg about x: local +z -> world -y
    g = m.gt_objects({"lid": {"pose": {"pos": [0, 0, 1], "quat": [c, s, 0, 0]}}}, plan)[0]
    assert np.allclose(g["pos"], [0, -0.1, 1.0], atol=1e-9)
