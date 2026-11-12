"""Spatial memory (no Neo4j needed): frames, fusion, relocation, regions, negative evidence."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.memory.graph import MemoryGraph
from crossbot.memory import spatial as S

T0 = 1_794_460_000.0


def obs(pos, t, robot="go2", eid="mug_1", std=0.03, frame="map", **kw):
    return S.ObjectObservation(robot=robot, sensor="front_d435i", stamp=t, frame_id=frame, position=list(pos), label="mug", score=0.9,
                               position_std=std, entity_id=eid, identity_confidence=0.9, **kw)


def lab():
    g = MemoryGraph()
    g.add_place("lab", "coffee lab", S.bbox_polygon(0, 0, 6.706, 12.802))
    g.add_place("coffee_station", "coffee station", S.bbox_polygon(4.3, 10.3, 6.706, 12.802), parent="lab")
    g.add_place("kitchenette", "kitchenette", S.bbox_polygon(0.0, 10.4, 4.3, 12.802), parent="lab")
    return g


def test_fusion_shrinks_uncertainty_and_sets_region():
    g = lab()
    r1 = g.ingest_observation(obs([5.75, 11.15, 0.92], T0))
    r2 = g.ingest_observation(obs([5.77, 11.13, 0.91], T0 + 1, robot="g1"))
    est = g.poses["mug_1"]
    assert est.n_obs == 2 and est.std < 0.03 and not r2["relocated"]
    assert abs(est.position[0] - 5.76) < 1e-6 and sorted(est.observers) == ["g1", "go2"]
    assert r1["located_in"] == "coffee_station" and g.current("mug_1", "located_in").obj == "coffee_station"   # smallest region wins


def test_relocation_closes_old_location_and_keeps_history():
    g = lab()
    g.ingest_observation(obs([5.75, 11.15, 0.92], T0))
    f_old = g.current("mug_1", "located_in")
    r = g.ingest_observation(obs([1.5, 12.2, 0.92], T0 + 600, robot="g1"))
    assert r["relocated"] and r["located_in"] == "kitchenette"
    assert f_old.valid_to == T0 + 600 and g.current("mug_1", "located_in").obj == "kitchenette"
    assert g.current("mug_1", "located_in", t=T0 + 10).obj == "coffee_station"          # as-of query
    assert len(g.pose_history["mug_1"]) == 1 and g.poses["mug_1"].n_obs == 1


def test_small_noise_is_not_a_relocation():
    g = lab()
    g.ingest_observation(obs([5.75, 11.15, 0.92], T0, std=0.05))
    r = g.ingest_observation(obs([5.80, 11.10, 0.93], T0 + 5, std=0.05))
    assert not r["relocated"] and g.poses["mug_1"].n_obs == 2


def test_frame_mismatch_rejected_and_transform_applied():
    g = lab()
    with pytest.raises(S.FrameError):
        g.ingest_observation(obs([1.0, 0.0, 0.5], T0, frame="go2/front_camera_optical"))
    wrong = S.Transform.from_pose("map", "g1/head_camera", [0, 0, 0], [0, 0, 0, 1], T0)
    with pytest.raises(S.FrameError):
        g.ingest_observation(obs([1.0, 0.0, 0.5], T0, frame="go2/front_camera_optical"), wrong)
    # camera at (5, 11, 1.2), yawed +90 deg about z: camera +x points to map +y
    q = [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    tf = S.Transform.from_pose("map", "go2/base", [5.0, 11.0, 1.2], q, T0)
    o = obs([0.5, 0.0, -0.3], T0, frame="go2/base", covariance=[0.04, 0, 0, 0, 0.0001, 0, 0, 0, 0.0001])
    o.position_std = None
    g.ingest_observation(o, tf)
    est = g.poses["mug_1"]
    assert np.allclose(est.position, [5.0, 11.5, 0.9], atol=1e-9)
    P = est.P
    assert P[1, 1] == pytest.approx(0.04) and P[0, 0] == pytest.approx(0.0001)          # covariance rotated with the frame
    late = S.Transform.from_pose("map", "go2/base", [5.0, 11.0, 1.2], q, T0 + 1.0)
    with pytest.raises(S.FrameError):
        g.ingest_observation(obs([0.5, 0, -0.3], T0, frame="go2/base"), late)


def test_observation_validation():
    g = lab()
    o = obs([5.7, 11.1, 0.9], T0); o.position_std = None
    with pytest.raises(S.ObservationError):
        g.ingest_observation(o)                                                         # uncertainty is mandatory
    with pytest.raises(S.ObservationError):
        g.ingest_observation(obs([5.7, 11.1, 0.9], T0, extent=[0.1, 0.1]))
    o2 = obs([5.7, 11.1, 0.9], T0); o2.source = "layout"
    with pytest.raises(S.ObservationError):
        g.ingest_observation(o2)


def test_unresolved_identity_is_kept_separate():
    g = lab()
    o = obs([5.7, 11.1, 0.9], T0, eid="mug_1", track_id="t7"); o.identity_confidence = 0.2
    r = g.ingest_observation(o)
    assert r["entity"] == "cand_go2_t7" and "mug_1" not in g.poses


def test_nearest_and_entities_in():
    g = lab()
    g.ingest_observation(obs([5.75, 11.15, 0.92], T0, eid="mug_1"))
    g.ingest_observation(obs([5.87, 11.0, 0.92], T0, eid="mug_2"))
    g.ingest_observation(obs([1.5, 12.2, 0.95], T0, eid="kettle"))
    near = g.nearest([5.8, 11.1, 0.9], k=2)
    assert [e for e, _ in near] == ["mug_1", "mug_2"] and near[0][1] < near[1][1]
    assert g.entities_in("coffee_station") == ["mug_1", "mug_2"] and g.entities_in("kitchenette") == ["kettle"]


def test_negative_evidence_possibly_moved_then_confirmed():
    g = lab()
    g.ingest_observation(obs([5.75, 11.15, 0.92], T0, robot="xarm7_bimanual"))
    # G1 camera at (5.75, 9.6, 1.3) looking north (+y) and slightly down: optical +z -> map +y
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)     # columns: optical x,y,z in map
    v = S.ViewObservation("g1", "head_d435i", T0 + 60, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0)
    out = g.ingest_view(v)
    assert out["possibly_moved"] == ["mug_1"] and g.current("mug_1", "presence").obj == "possibly_moved"
    assert g.current("mug_1", "presence").observer == "g1"                               # cross-robot negative evidence
    for dt in (65, 70):                                                                  # confidence 1 -> 0.5 -> 0.25 -> 0.125 < 0.2
        g.ingest_view(S.ViewObservation("g1", "head_d435i", T0 + dt, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0))
    assert g.current("mug_1", "presence").obj == "missing"
    occl = S.ViewObservation("g1", "head_d435i", T0 + 75, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0, occluded_entity_ids=["mug_1"])
    assert g.ingest_view(occl)["missing"] == []                                          # occluded: no extra penalty
    r = g.ingest_observation(obs([5.76, 11.15, 0.92], T0 + 80, robot="g1"))
    assert g.current("mug_1", "presence").obj == "confirmed" and g.poses["mug_1"].status == "confirmed"
    behind = S.ViewObservation("g1", "head_d435i", T0 + 90, "map", [5.75, 12.5, 1.3], S.R_to_quat(R), 87, 58, 4.0)
    assert g.ingest_view(behind)["possibly_moved"] == []                                 # object behind the camera



def test_coffee_lab_layout_import_is_prior_knowledge_and_idempotent():
    from crossbot.memory.layout import load_semantic_map
    p = os.path.join(os.path.dirname(__file__), "..", "envs", "coffee_lab", "maps", "coffee_lab_semantic.json")
    if not os.path.exists(p):
        pytest.skip("coffee-lab semantic map not present")
    g = MemoryGraph()
    a = load_semantic_map(g, p)
    assert all(f.source == "layout" and f.observer == "layout" for f in g.facts.values())
    assert all(f.confidence < 1 for f in g.facts.values() if f.predicate != "part_of")       # placeholder layout: not certain
    assert all(est.status == "layout" and est.n_obs == 0 for est in g.poses.values())          # priors, not observations
    tp = g.current("tray_pickup", "located_in")
    assert tp is not None and g.regions[tp.obj].contains(g.poses["tray_pickup"].position)    # located_in from coordinates
    assert any(f.obj == "corridor" for f in g.facts_of("main_entrance", include_incoming=False, predicate="connects"))
    b = load_semantic_map(g, p)
    assert b["facts"] == a["facts"]                                                            # re-import changes nothing
    measured = [g.poses["mug_1"].position[0] + 0.04, g.poses["mug_1"].position[1], g.poses["mug_1"].position[2]]
    g.ingest_observation(obs(measured, T0, robot="xarm7_bimanual"))                          # a real observation replaces the prior
    assert g.poses["mug_1"].status == "confirmed" and g.poses["mug_1"].n_obs == 1
    assert np.allclose(g.poses["mug_1"].position, measured) and g.poses["mug_1"].std == pytest.approx(0.03)   # not averaged with the layout
