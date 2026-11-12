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
    assert est.n_obs == 2 and est.std < 0.03 and not r2["relocated"]      # two robots = two independent sensor streams
    assert abs(est.position[0] - 5.76) < 1e-6 and sorted(est.observers) == ["g1", "go2"]
    assert r1["located_in"] == "coffee_station" and g.current("mug_1", "located_in").obj == "coffee_station"   # smallest region wins


def test_relocation_closes_old_location_and_keeps_history():
    g = lab()
    g.ingest_observation(obs([5.75, 11.15, 0.92], T0))
    f_old = g.current("mug_1", "located_in")
    r1 = g.ingest_observation(obs([1.5, 12.2, 0.92], T0 + 600, robot="g1"))           # first far sighting: held, not fused
    assert r1["held"] and not r1["relocated"] and g.current("mug_1", "located_in").obj == "coffee_station"
    assert g.poses["mug_1"].position[0] == pytest.approx(5.75) and g.poses["mug_1"].pending["n"] == 1
    r = g.ingest_observation(obs([1.52, 12.21, 0.92], T0 + 601, robot="g1"))          # agreeing second sighting confirms
    assert r["relocated"] and r["located_in"] == "kitchenette" and not r["held"]
    assert f_old.valid_to == T0 + 600 and g.current("mug_1", "located_in").obj == "kitchenette"   # move dated to first evidence
    assert g.current("mug_1", "located_in").valid_from == T0 + 600
    assert g.current("mug_1", "located_in", t=T0 + 10).obj == "coffee_station"          # as-of query
    assert len(g.pose_history["mug_1"]) == 1 and g.poses["mug_1"].n_obs == 2 and g.poses["mug_1"].pending is None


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



# ---------------- regression: correlated repeated views (perception report, 116 views -> 1.1 mm) ----------------
def _views(g, n, bias, std, robot="xarm7_bimanual", sensor="bird_eye", t0=T0, seed=0, true=(5.75, 11.15, 0.92)):
    rng = np.random.default_rng(seed)
    for i in range(n):
        p = np.asarray(true) + np.asarray(bias) + rng.normal(0, std * 0.3, 3)       # mostly systematic (same surface, same view)
        o = S.ObjectObservation(robot, sensor, t0 + i, "map", p.tolist(), "cube", 0.9, position_std=std, entity_id="cube", identity_confidence=0.95)
        g.ingest_observation(o)
    return g.poses["cube"]


def test_repeated_views_do_not_collapse_uncertainty():
    ci = _views(lab(), 116, [0.015, 0, 0], 0.015)
    kal = _views(MemoryGraph(fusion="kalman", min_std_m=0.0), 116, [0.015, 0, 0], 0.015)
    assert ci.n_obs == 116 and ci.std >= 0.0149          # never more certain than one view of a biased surface
    assert kal.std < 0.002                                 # what independent-measurement fusion claimed (the reported bug)
    err = abs(ci.position[0] - 5.75)
    assert err <= 2.5 * ci.std                             # consistent: the 1.5 cm bias is inside the stated uncertainty


def test_cross_view_bias_stays_consistent():
    """Two sensors with opposite systematic biases: CI stays consistent, Kalman becomes overconfident."""
    for mode, ok in (("per_sensor", True), ("kalman", False)):
        g = MemoryGraph(fusion=mode, min_std_m=0.0)
        _views(g, 100, [0.02, 0, 0], 0.025, sensor="bird_eye", seed=1)
        est = _views(g, 5, [-0.02, 0, 0], 0.025, robot="g1", sensor="head_d435i", t0=T0 + 200, seed=2)
        err = float(np.linalg.norm(np.asarray(est.position) - [5.75, 11.15, 0.92]))
        assert (err <= 2.5 * est.std) is ok, (mode, err, est.std)
        assert sorted(est.observers) == ["g1", "xarm7_bimanual"]


def test_independent_share_averages_down():
    """Within one sensor stream only the independent share of each view's covariance averages away."""
    def run(total, ind, n=100):
        g = MemoryGraph(min_std_m=0.0)
        rng = np.random.default_rng(3)
        for i in range(n):
            p = np.array([5.75, 11.15, 0.92]) + rng.normal(0, ind, 3)
            g.ingest_observation(S.ObjectObservation("g1", "head", T0 + i, "map", p.tolist(), "cube", 0.9, position_std=total,
                                                     independent_std=ind, entity_id="cube", identity_confidence=0.95))
        return g.poses["cube"]
    allind = run(0.01, 0.01)
    assert allind.std == pytest.approx(0.001, rel=0.05)               # all independent: Kalman behaviour (0.01 / sqrt(100))
    mixed = run(0.015, 0.002)
    assert 0.0140 <= mixed.std <= 0.0151                               # bias share (sqrt(15^2 - 2^2) = 14.9 mm) stays
    assert abs(mixed.position[0] - 5.75) < 0.001                       # mean averages the noise


def test_independent_std_validation():
    with pytest.raises(S.ObservationError):
        S.ObjectObservation("g1", "head", T0, "map", [0, 0, 0], "cube", 0.9, position_std=0.01, independent_std=0.05).validate()


def test_fusion_is_order_independent():
    rng = np.random.default_rng(5)
    views = [(["g1", "go2", "xarm7_bimanual"][i % 3], (np.array([5.75, 11.15, 0.92]) + rng.normal(0, 0.01, 3)).tolist(), 0.01 + 0.005 * (i % 4))
             for i in range(40)]
    res = []
    for perm in (range(40), rng.permutation(40), rng.permutation(40)):
        g = MemoryGraph()
        for k, i in enumerate(perm):
            r, p, s = views[i]
            g.ingest_observation(S.ObjectObservation(r, "cam", T0 + k, "map", p, "cube", 0.9, position_std=s, independent_std=0.004,
                                                     entity_id="cube", identity_confidence=0.95))
        res.append((g.poses["cube"].position, g.poses["cube"].std))
    for p, s in res[1:]:
        assert np.allclose(p, res[0][0], atol=1e-9) and s == pytest.approx(res[0][1])


def test_covariance_floor():
    est = _views(MemoryGraph(fusion="kalman", min_std_m=0.004), 200, [0, 0, 0], 0.01)
    assert np.linalg.eigvalsh(est.P).min() >= 0.004 ** 2 - 1e-12


# ---------------- regression: entity merge (perception merged B into A) ----------------
def _two_cubes():
    g = lab()
    g.add_entity("tray", "object", "tray")
    mk = lambda p, t, eid, r="go2": S.ObjectObservation(r, "front_d435i", t, "map", p, "cube", 0.9, position_std=0.02, entity_id=eid, identity_confidence=0.9)
    g.ingest_observation(mk([5.75, 11.15, 0.92], T0, "cube_a", "xarm7_bimanual"))
    g.ingest_observation(mk([5.77, 11.16, 0.92], T0 + 5, "cube_b", "g1"))
    g.assert_fact("tray", "near", "cube_b", T0 + 6, observer="g1")
    return g, mk


def test_merge_retires_duplicate_identity_pose_and_facts():
    g, mk = _two_cubes()
    loc_b = g.current("cube_b", "located_in")
    out = g.merge_entities("cube_a", "cube_b", T0 + 10, evidence=["merge d2=0.4"])
    assert out["merged"] and out["pose"].startswith("fused")
    a, b = g.poses["cube_a"], g.poses["cube_b"]
    assert b.status == "merged" and a.status == "confirmed" and a.n_obs == 2 and sorted(a.observers) == ["g1", "xarm7_bimanual"]
    assert a.std <= 0.02 + 1e-9 and 5.75 <= a.position[0] <= 5.77
    assert g.current("cube_b", "same_as").obj == "cube_a" and "cube_b" in g.entities["cube_a"].aliases
    assert loc_b.valid_to == T0 + 10 and g.current("cube_b", "located_in") is None
    assert g.current("tray", "near").obj == "cube_a"                                     # relation pointing at B now points at A
    assert g.canonical("cube_b") == "cube_a"
    assert [e for e, _ in g.nearest([5.76, 11.15, 0.92], k=5)] == ["cube_a"]              # no active duplicate
    assert "cube_b" not in g.entities_in("coffee_station")
    assert g.merge_entities("cube_a", "cube_b", T0 + 11)["merged"] is False                # idempotent


def test_merged_duplicate_never_goes_missing_and_later_ids_redirect():
    g, mk = _two_cubes()
    g.merge_entities("cube_a", "cube_b", T0 + 10)
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    v = S.ViewObservation("g1", "head_d435i", T0 + 60, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0, seen_entity_ids=["cube_b"])
    out = g.ingest_view(v)                                                                # seen under the old id = seen as A
    assert out == {"possibly_moved": [], "missing": [], "confirmed": []} and g.current("cube_b", "presence") is None
    g.ingest_view(S.ViewObservation("g1", "head_d435i", T0 + 70, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0))
    assert g.current("cube_a", "presence").obj == "possibly_moved" and g.current("cube_b", "presence") is None
    r = g.ingest_observation(mk([5.76, 11.15, 0.92], T0 + 80, "cube_b"))                  # perception still uses B's id
    assert r["entity"] == "cube_a" and g.poses["cube_a"].status == "confirmed" and g.poses["cube_b"].status == "merged"



# ---------------- regression: view-dependent centroids vs relocation (perception Go2 v5: chair legs vs seat) ----------------
def _chair(g, eid="chair_1", t0=T0):
    mk = lambda p, t, ext, std=0.05: S.ObjectObservation("go2", "front_d435i", t, "map", p, "chair", 0.8, position_std=std, extent=ext,
                                                         entity_id=eid, identity_confidence=0.9)
    for i in range(20):                                                       # seat + back visible: centroid at mid height
        g.ingest_observation(mk([0.82, 3.68, 0.30], t0 + i, [0.40, 0.40, 0.70]))
    return mk


def test_partial_view_centroid_shift_is_not_a_relocation():
    """A single leg-only view (centroid 0.4 m away, near the floor) must neither relocate nor be fused as a move."""
    g = lab()
    mk = _chair(g)
    r = g.ingest_observation(mk([1.10, 3.63, 0.02], T0 + 30, [0.02, 0.02, 0.10]))
    assert not r["relocated"] and not r.get("held")                          # inside the chair's own size: same object
    assert g.poses["chair_1"].n_obs == 21 and g.poses["chair_1"].extent_max == pytest.approx([0.40, 0.40, 0.70])


def test_single_outlier_is_held_then_discarded():
    g = lab()
    mk = _chair(g)
    r = g.ingest_observation(mk([2.30, 3.60, 0.30], T0 + 30, [0.4, 0.4, 0.7], std=0.03))     # 1.5 m away, once
    assert r["held"] and not r["relocated"] and g.poses["chair_1"].position[0] == pytest.approx(0.82)
    r = g.ingest_observation(mk([0.83, 3.67, 0.31], T0 + 31, [0.4, 0.4, 0.7]))              # back at the old place
    assert not r["relocated"] and g.poses["chair_1"].pending is None and g.poses["chair_1"].n_obs == 21
    assert not g.pose_history.get("chair_1")


def test_disagreeing_outliers_do_not_confirm_each_other():
    g = lab()
    mk = _chair(g)
    assert g.ingest_observation(mk([2.30, 3.60, 0.30], T0 + 30, [0.4, 0.4, 0.7], std=0.03))["held"]
    r = g.ingest_observation(mk([0.80, 5.40, 0.30], T0 + 31, [0.4, 0.4, 0.7], std=0.03))     # far from old AND from candidate
    assert r["held"] and not r["relocated"] and g.poses["chair_1"].pending["n"] == 1


def test_possibly_moved_object_relocates_on_one_sighting():
    """View evidence already said the object is gone, so a single consistent sighting elsewhere commits the move."""
    g = lab()
    mk = _chair(g)
    g.poses["chair_1"].status = "possibly_moved"
    r = g.ingest_observation(mk([2.30, 3.60, 0.30], T0 + 30, [0.4, 0.4, 0.7], std=0.03))
    assert r["relocated"] and not r["held"]



# ---------------- dynamic entities: people (perception request, issue #14) ----------------
def _person(p, t, std=0.05, robot="go2", eid="cust_1", sensor="front_d435i", ext=(0.4, 0.3, 1.2)):
    return S.ObjectObservation(robot, sensor, t, "map", list(p), "person", 0.8, position_std=std, extent=list(ext), entity_id=eid,
                               identity_confidence=0.9)


def _look_at_station(t, robot="go2"):
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    return S.ViewObservation(robot, "front_d435i", t, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0)


def test_person_uses_last_seen_window_not_long_run_fusion():
    g = lab()
    for i in range(30):                                                            # 10 Hz for 3 s, same spot
        g.ingest_observation(_person([5.75, 11.15, 0.5], T0 + 0.1 * i), entity_type="person")
    est = g.poses["cust_1"]
    assert g.entities["cust_1"].type == "person" and est.n_obs == 30
    assert est.std == pytest.approx(0.05)                                          # never more certain than one view
    assert len(est.recent) <= 26 and min(r["t"] for r in est.recent) >= T0 + 2.9 - 2.5 - 1e-9


def test_walking_person_tracks_recent_positions():
    g = lab()
    for i in range(40):                                                            # walks 1 cm per 0.1 s along x
        g.ingest_observation(_person([5.0 + 0.01 * i, 11.15, 0.5], T0 + 0.1 * i, std=0.03), entity_type="person")
    x = g.poses["cust_1"].position[0]
    assert 5.0 + 0.01 * 39 - 0.15 <= x <= 5.0 + 0.01 * 39                          # lags by at most the window, not the whole walk
    assert not g.pose_history.get("cust_1")


def test_person_gate_failure_moves_at_once_and_is_dated():
    g = lab()
    for i in range(10):
        g.ingest_observation(_person([5.75, 11.15, 0.5], T0 + 0.1 * i), entity_type="person")
    f_old = g.current("cust_1", "located_in")
    r = g.ingest_observation(_person([1.5, 12.2, 0.5], T0 + 5), entity_type="person")
    assert r["relocated"] and not r["held"] and r["located_in"] == "kitchenette"
    assert f_old.valid_to == T0 + 5 and g.current("cust_1", "located_in").valid_from == T0 + 5
    assert g.poses["cust_1"].position == pytest.approx([1.5, 12.2, 0.5]) and len(g.poses["cust_1"].recent) == 1


def test_person_never_missing_from_empty_views_and_goes_last_seen():
    g = lab()
    for i in range(5):
        g.ingest_observation(_person([5.75, 11.15, 0.5], T0 + 0.1 * i), entity_type="person")
    out = g.ingest_view(_look_at_station(T0 + 1))                                   # one empty view: a detector miss
    assert "cust_1" not in out["possibly_moved"] + out["missing"] + out.get("last_seen", [])
    assert g.poses["cust_1"].status == "confirmed" and g.current("cust_1", "presence") is None
    out = g.ingest_view(_look_at_station(T0 + 2))                                   # second empty view: they left
    assert out["last_seen"] == ["cust_1"] and g.poses["cust_1"].status == "last_seen"
    f = g.current("cust_1", "presence")
    assert f.obj == "last_seen" and f.capability_context["age_s"] == pytest.approx(1.6)
    for _ in range(5):
        g.ingest_view(_look_at_station(T0 + 3))
    assert g.poses["cust_1"].status == "last_seen" and g.current("cust_1", "presence").obj == "last_seen"
    r = g.ingest_observation(_person([5.70, 11.10, 0.5], T0 + 4), entity_type="person")   # back again
    assert g.poses["cust_1"].status == "confirmed" and g.current("cust_1", "presence").obj == "confirmed" and r["facts"]


def test_person_staleness_without_views():
    g = lab()
    g.ingest_observation(_person([5.75, 11.15, 0.5], T0), entity_type="person")
    assert g.refresh_dynamic(T0 + 5) == [] and g.last_seen_age("cust_1", T0 + 5) == pytest.approx(5.0)
    assert g.refresh_dynamic(T0 + 11) == ["cust_1"]
    assert g.poses["cust_1"].status == "last_seen" and g.current("cust_1", "presence").capability_context["age_s"] == pytest.approx(11.0)
    assert g.poses["cust_1"].position == pytest.approx([5.75, 11.15, 0.5])        # location kept as last seen
    assert g.refresh_dynamic(T0 + 20) == []                                        # idempotent


def test_object_typed_entity_upgrades_to_person_and_objects_stay_static():
    g = lab()
    g.ingest_observation(_person([5.75, 11.15, 0.5], T0))                           # bridge before its change: entity_type object
    assert g.entities["cust_1"].type == "object"
    g.ingest_observation(_person([5.76, 11.15, 0.5], T0 + 0.1), entity_type="person")
    assert g.entities["cust_1"].type == "person" and g.is_dynamic("cust_1")
    for i in range(20):                                                            # a static object is unaffected
        g.ingest_observation(S.ObjectObservation("go2", "front_d435i", T0 + i, "map", [5.2, 11.0, 0.9], "cup", 0.9, position_std=0.02,
                                                 entity_id="cup_1", identity_confidence=0.9))
    out = g.ingest_view(_look_at_station(T0 + 30))
    assert "cup_1" in out["possibly_moved"] and g.poses["cup_1"].recent is None
