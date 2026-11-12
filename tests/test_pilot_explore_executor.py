"""Go2 exploration executor + explore_lite adapter (synthetic CPU tests; NOT evidence of physical exploration)."""
import math
from types import SimpleNamespace as NS
import numpy as np
from crossbot.pilot.exploration import ExplorationConfig, ExplorationScheduler, Grid, Region, combine_score, frontier_key, perception_for
from crossbot.pilot.explore_executor import ExecutorConfig, ExploreExecutor, footprint_clear, open_heading
from crossbot.pilot.frontier_adapter import frontiers_from_markers

OK = {"robots": {"go2": {"healthy": True, "lag_s": 0.4}, "g1": {"healthy": False, "lag_s": 99}}}


def room(known_cols=30):
    d = np.full((80, 80), -1, np.int8)          # 4 x 4 m at 5 cm
    d[:, :known_cols] = 0
    d[0, :] = d[-1, :] = 100; d[:, 0] = 100
    return Grid(d, 0.05, (0.0, 0.0))


def exe(sweep=True, **kw):
    s = ExplorationScheduler(ExplorationConfig(robot_radius_m=0.25, **kw), [Region("seating", [(3.0, 3.0), (3.5, 3.0), (3.5, 3.5), (3.0, 3.5)])])
    return ExploreExecutor(s, ExecutorConfig(), sweep=sweep)


def test_sweep_is_right_turn_only_then_goal_toward_open_space():
    e, g = exe(), room()
    yaw, t = math.pi / 2, 0.0
    a = e.tick(t, (0.6, 2.0, yaw), 0.1, g, OK)
    assert a.cmd_vel == (0.0, 0.0, -0.5) and a.send_goal is None      # in place, right, no forward velocity
    while e.phase == "SWEEP" and t < 60:
        t += 0.5; yaw = math.atan2(math.sin(yaw - 0.25), math.cos(yaw - 0.25))
        a = e.tick(t, (0.6, 2.0, yaw), 0.1, g, OK)
        if e.phase == "SWEEP":
            assert a.cmd_vel[0] == 0.0 and a.cmd_vel[1] == 0.0 and a.cmd_vel[2] < 0
    done = [ev for ev in e.events if ev["ev"] == "sweep_done"][0]
    assert done["turned_rad"] >= 2 * math.pi - 0.3
    assert abs(math.atan2(math.sin(yaw - done["target"]), math.cos(yaw - done["target"]))) <= 0.35 + 0.25
    goals = [ev for ev in e.events if ev["ev"] == "goal"]
    assert goals and goals[0]["key"].startswith("f@") and goals[0]["t"] >= done["t"]   # first goal only after the sweep


def test_sweep_skipped_when_footprint_ring_occupied():
    g = room(); g.data[40, 13] = 100                                  # obstacle 0.1 m from the robot centre
    e = exe()
    a = e.tick(0, (0.6, 2.0, 0.0), 0.1, g, OK)
    assert any(ev["ev"] == "sweep_skipped" for ev in e.events) and a.cmd_vel != (0.0, 0.0, -0.5)


def test_pause_cancels_goal_on_localization_loss_and_unhealthy_go2_only():
    e, g = exe(sweep=False), room()
    a = e.tick(0, (0.6, 2.0, 0.0), 0.1, g, OK); assert a.send_goal
    a = e.tick(1, (0.6, 2.0, 0.0), 5.0, g, OK)                       # stale TF -> localization lost
    assert a.cancel_goal and a.cmd_vel == (0.0, 0.0, 0.0) and e.goal is None
    bad = {"robots": {"go2": {"healthy": False, "lag_s": 0.3}}}
    a = e.tick(2, (0.6, 2.0, 0.0), 0.1, g, bad)
    assert a.send_goal is None and a.status["phase"] == "PAUSE"
    # a failing G1 stream does not pause the Go2 (OK has g1 unhealthy)
    assert e.tick(3, (0.6, 2.0, 0.0), 0.1, g, OK).send_goal is not None
    assert perception_for({"state": "paused", "robots": {"go2": {"healthy": True}}}, "go2")["healthy"] is False


def test_goal_timeout_counts_failure_then_backoff():
    e, g = exe(sweep=False, max_retries=0, backoff_s=50), room()
    e.cfg.goal_timeout_s = 10
    a = e.tick(0, (0.6, 2.0, 0.0), 0.1, g, OK); k = a.goal_key
    a = e.tick(11, (0.6, 2.0, 0.0), 0.1, g, OK)
    assert a.cancel_goal and e.goal is None
    a = e.tick(12, (0.6, 2.0, 0.0), 0.1, g, OK)
    assert a.goal_key != k                                           # blacklisted with backoff


def test_vlm_scores_combination_rules():
    cfg = ExplorationConfig()
    c = {"key": "f@1.00,1.00", "cells": 20, "dist": 1.0}
    base = 10.0
    assert combine_score(c, None, 0, cfg) == base
    assert combine_score(c, {c["key"]: {"vlm": 1.0, "source": "vlm", "age_s": 2}}, 0, cfg) == base * 1.5
    assert combine_score(c, {c["key"]: {"vlm": 1.0, "source": "vlm", "age_s": 30}}, 0, cfg) == base      # stale
    assert combine_score(c, {c["key"]: {"vlm": None, "source": "timeout", "age_s": 1}}, 0, cfg) == base
    assert combine_score(c, {c["key"]: {"vlm": 0.1, "source": "vlm", "blocked": True, "blocked_confidence": 0.5, "age_s": 1}}, 0, cfg) == base * 0.6
    assert combine_score(c, {c["key"]: {"vlm": 0.1, "source": "vlm", "blocked": True, "blocked_confidence": 0.9, "age_s": 1}}, 0, cfg) is None
    assert frontier_key(1.01, 0.99) == "f@1.00,1.00"


def test_explore_lite_markers_to_world_frontiers():
    P = lambda x, y: NS(x=x, y=y)
    blue, red = NS(r=0.0, g=0.0, b=1.0), NS(r=1.0, g=0.0, b=0.0)
    ms = [NS(ns="frontiers", action=0, type=8, id=0, points=[P(1, 0), P(1, 0.05), P(1, 0.1)], color=blue),
          NS(ns="frontiers", action=0, type=2, id=1, pose=NS(position=P(1.0, 0.05)), color=NS(r=0, g=1, b=0)),
          NS(ns="frontiers", action=0, type=8, id=2, points=[P(2, 2)] * 12, color=red),
          NS(ns="frontiers", action=0, type=2, id=3, pose=NS(position=P(2, 2)), color=NS(r=0, g=1, b=0)),
          NS(ns="frontiers", action=2, type=8, id=4, points=[], color=blue)]
    T = np.array([[0, -1, 0.5], [1, 0, 1.7], [0, 0, 1.0]])            # world <- SLAM map (Go2 start, yaw 90 deg)
    f = frontiers_from_markers(ms, T)
    assert len(f) == 2 and f[0]["cells"] == 3 and not f[0]["blacklisted"] and f[1]["blacklisted"]
    assert abs(f[0]["x"] - (0.5 - 0.05)) < 1e-9 and abs(f[0]["y"] - (1.7 + 1.0)) < 1e-9


def test_external_frontiers_drive_decision():
    e, g = exe(sweep=False, min_frontier_cells=3), room()
    ext = [{"x": 1.5, "y": 1.0, "cells": 40, "origin": "explore_lite"}, {"x": 1.5, "y": 3.0, "cells": 4, "origin": "explore_lite"}]
    a = e.tick(0, (0.6, 2.0, 0.0), 0.1, g, OK, frontiers=ext)
    assert a.send_goal and abs(a.send_goal[1] - 1.0) < 0.6 and all(fr["origin"] == "explore_lite" for fr in a.frontiers)


def test_helpers():
    g = room()
    assert footprint_clear(g, (0.6, 2.0), 0.45) and not footprint_clear(None, (0, 0), 0.4)
    h = open_heading(g, (0.6, 2.0))
    assert abs(h) < math.pi / 2                                       # longest free ray points into the room, not at the west wall
