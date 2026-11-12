"""Exploration scheduler on synthetic grids (unit tests only; NOT evidence that the robot explores in physics)."""
import math
import numpy as np
import pytest
from crossbot.pilot.exploration import ExplorationConfig, ExplorationScheduler, Grid, Region, frontier_clusters

OK = {"healthy": True, "lag_s": 0.5}


def room(known_cols=20):
    d = np.full((60, 60), -1, np.int8)          # 3 x 3 m at 5 cm
    d[:, :known_cols] = 0
    d[0, :] = d[-1, :] = 100; d[:, 0] = 100
    return Grid(d, 0.05, (0.0, 0.0))


def regions():
    return [Region("seating", [(2.0, 2.0), (2.8, 2.0), (2.8, 2.8), (2.0, 2.8)]), Region("door", [(0.3, 0.3), (0.8, 0.3), (0.8, 0.8), (0.3, 0.8)])]


def test_frontier_first_then_revisit_by_staleness():
    s = ExplorationScheduler(ExplorationConfig(robot_radius_m=0.2), regions())
    g = room()
    d = s.decide(0.0, g, (0.5, 1.5), localized=True, perception=OK)
    assert d.action == "goto" and d.mode == "explore" and 0.6 < d.goal[0] < 1.0          # pulled back from the frontier at x = 1.0 m by the robot radius
    full = room(60)
    d = s.decide(1.0, full, (0.5, 1.5), localized=True, perception=OK)
    assert d.mode == "revisit" and d.reason == "never observed"
    s.mark_viewed("seating", 2.0, True); s.mark_viewed("door", 2.0, True)
    assert s.decide(10.0, full, (0.5, 1.5), localized=True, perception=OK).action == "idle"   # nothing stale yet
    d = s.decide(200.0, full, (0.5, 1.5), localized=True, perception=OK)
    assert d.mode == "revisit" and d.reason.startswith("stale")


def test_request_and_memory_freshness():
    cfg = ExplorationConfig(robot_radius_m=0.2, region_weights={"door": 0.1})
    s = ExplorationScheduler(cfg, regions())
    full = room(60)
    s.mark_viewed("seating", 0.0, True); s.mark_viewed("door", 0.0, True)
    s.control("resurvey:seating", 5.0)
    d = s.decide(6.0, full, (0.5, 1.5), localized=True, perception=OK)
    assert d.target == "region:seating" and d.reason == "requested resurvey"
    # a fresh memory observation of the region counts as evidence, so no blind revisit
    s2 = ExplorationScheduler(ExplorationConfig(robot_radius_m=0.2), regions())
    d = s2.decide(500.0, full, (0.5, 1.5), localized=True, perception=OK, memory_fresh={"seating": 499.0, "door": 498.0})
    assert d.action == "idle"


def test_safety_pauses_and_nothing_marked_when_unhealthy():
    s = ExplorationScheduler(ExplorationConfig(), regions())
    g = room()
    assert s.decide(0, g, (0.5, 1.5), localized=False, perception=OK).action == "pause"
    assert s.decide(0, g, (0.5, 1.5), localized=True, perception={"healthy": True, "lag_s": 9}).action == "pause"
    assert s.decide(0, g, (0.5, 1.5), localized=True, perception=None).action == "pause"
    assert not s.mark_viewed("seating", 1.0, perception_healthy=False) and "seating" not in s.visited
    s.control("pause", 1); assert s.decide(1, g, (0.5, 1.5), localized=True, perception=OK).action == "pause"
    s.control("resume", 2); s.control("stop", 3)
    assert s.decide(3, g, (0.5, 1.5), localized=True, perception=OK).action == "stop"
    with pytest.raises(ValueError):
        s.control("dance", 4)


def test_bounded_retries_then_backoff():
    s = ExplorationScheduler(ExplorationConfig(robot_radius_m=0.2, max_retries=1, backoff_s=10), regions())
    g = room()
    d = s.decide(0, g, (0.5, 1.5), localized=True, perception=OK)
    s.result(d.target, False, 1.0, d.goal[:2]); s.result(d.target, False, 2.0, d.goal[:2])
    d2 = s.decide(3, g, (0.5, 1.5), localized=True, perception=OK)
    assert d2.target != d.target                                        # blacklisted for 10 s
    d3 = s.decide(13, g, (0.5, 1.5), localized=True, perception=OK)
    assert d3.target == d.target                                        # backoff expired


def test_frontier_clusters_and_map_transform():
    g = room()
    cl = frontier_clusters(g, 8)
    assert len(cl) == 1 and all(c == 19 for _, c in cl[0])
    T = np.array([[0, -1, 0.5], [1, 0, 1.7], [0, 0, 1.0]])              # world <- SLAM map (Go2 start yaw 90 deg)
    g2 = Grid(g.data, 0.05, (0.0, 0.0), T)
    x, y = g2.cell_to_world(0, 0)
    assert abs(x - (0.5 - 0.025)) < 1e-9 and abs(y - (1.7 + 0.025)) < 1e-9
    assert g2.world_to_cell(x, y) == (0, 0)


def test_config_from_pack():
    pack = {"exploration": {"default_revisit_period_s": 60, "robots": {"go2": {"robot_radius_m": 0.45}}, "unknown_key": 1}}
    c = ExplorationConfig.from_pack(pack, "go2")
    assert c.default_revisit_period_s == 60 and c.robot_radius_m == 0.45
