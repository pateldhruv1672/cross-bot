"""Dynamic people and retired identities must never silently become current delivery targets."""
import numpy as np
import pytest
from crossbot.memory.graph import MemoryGraph
from crossbot.memory.spatial import ObjectObservation
from crossbot.pilot.goal_resolver import GoalRefused, resolve_goal, resolve_memory_goal


def world():
    g = MemoryGraph(None, "test")
    t = 1_794_400_000.0
    g.add_entity("guest", "person", "guest")
    g.ingest_observation(ObjectObservation("go2", "front", t, "map", [3, 3, 0.4], "person", position_std=0.1,
                                          entity_id="guest", identity_confidence=1.0), entity_type="person")
    m = {"occupied": np.zeros((160,160),bool), "res":0.05,"origin":[0,0]}
    return g,t,m


def test_person_expires_before_resolving():
    g,t,m = world()
    goal = resolve_memory_goal(g,"guest","g1",[1,3],m,t+1)
    assert goal.status == "confirmed" and goal.age_s == 1
    with pytest.raises(GoalRefused) as e:
        resolve_memory_goal(g,"guest","g1",[1,3],m,t+11)
    assert e.value.rule == "last_seen"
    goal = resolve_memory_goal(g,"guest","g1",[1,3],m,t+11,allow_last_seen=True)
    assert goal.status == "last_seen" and goal.age_s == 11
    assert goal.goal_tolerance_m >= 0.2 + 0.3 * 11 - 1e-6 or goal.goal_tolerance_m == 3.0


def test_retired_pose_is_refused_and_graph_canonicalizes():
    g,t,m = world()
    g.add_entity("duplicate","person","duplicate")
    g.ingest_observation(ObjectObservation("go2","front",t,"map",[3.01,3,0.4],"person",position_std=0.1,
                                          entity_id="duplicate",identity_confidence=1.0),entity_type="person")
    g.merge_entities("guest","duplicate",t+0.1)
    with pytest.raises(GoalRefused) as e:
        resolve_goal(g.poses,"duplicate","g1",[1,3],m,t+1)
    assert e.value.rule == "merged"
    assert resolve_memory_goal(g,"duplicate","g1",[1,3],m,t+1).entity_id == "guest"
