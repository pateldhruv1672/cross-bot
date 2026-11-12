"""Go2 navigation body for the robot-local ActuatorGate (crossbot.agent.actuation, the SINGLE actuator owner).

Exploration is a Go2 skill, not a parallel commander (coordinator / integration agreement 2026-11-12): the exploration
executor never publishes /cmd_vel. Every motion is one gate command (journaled intent/outcome, OS lock per robot so a
second commander process cannot start) executed through Nav2 actions, so it passes Nav2's velocity_smoother and
collision_monitor (with the stale-scan guard) like any other navigation:

  navigate_to / explore_frontier / move_to   -> NavigateToPose (goal in the SLAM map frame)
  survey                                     -> Nav2 Spin behavior (signed angle; negative = right turn), collision-checked
                                                against the local costmap by Nav2

safe_stop(): cancel the active goal (and every goal on the Go2's motion actions), then wait for MEASURED quiescence on
the estimator twist (/odometry/filtered). Acknowledged only when |v| and |w| are <= QUIESCENT_SPEED; otherwise the gate
records an unacknowledged stop (crossbot.agent.actuation.stop_status contract).

Same code for simulation and hardware; on the physical Go2 the Nav2 /cmd_vel feeds the stock Sport controller (PR #46).
The ROS plumbing is passed in (node + action/message classes), so the decision logic is testable without ROS.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, Optional

MOTION_ACTIONS = ("navigate_to", "explore_frontier", "move_to", "survey")
QUIESCENT_SPEED = 0.01


def _yaw_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class Go2Nav2Body:
    def __init__(self, nav_client, spin_client, goal_builder: Callable[[list], Any], spin_goal_builder: Callable[[float], Any],
                 twist_source: Callable[[], Optional[tuple]], cancel_all: Callable[[], None],
                 clock: Callable[[], float] = time.monotonic, goal_timeout_s: float = 180.0, stop_timeout_s: float = 3.0,
                 poll_s: float = 0.05):
        """nav_client / spin_client: rclpy ActionClient-like (wait_for_server, send_goal_async).
        goal_builder(pose_world) -> NavigateToPose.Goal (or None if the world->map transform is unknown).
        spin_goal_builder(angle_rad) -> Spin.Goal. twist_source() -> (vx, vy, wz) latest estimator twist or None.
        cancel_all(): cancel every goal on the Go2's motion actions (scan_guard-style zero-id cancel)."""
        self.nav, self.spin = nav_client, spin_client
        self.goal_builder, self.spin_goal_builder = goal_builder, spin_goal_builder
        self.twist_source, self.cancel_all = twist_source, cancel_all
        self.clock, self.goal_timeout_s, self.stop_timeout_s, self.poll_s = clock, goal_timeout_s, stop_timeout_s, poll_s
        self._handle = None
        self._cancel = threading.Event()
        self.last: Dict[str, Any] = {}

    # ------------------------------------------------------------------ body contract
    def observe(self) -> Dict[str, Any]:
        tw = self.twist_source()
        return {"facts": [], "entities": [], "twist": tw, "moving": None if tw is None else self._speed(tw) > QUIESCENT_SPEED}

    @staticmethod
    def _speed(tw) -> float:
        return max(math.hypot(tw[0], tw[1]), abs(tw[2]))

    def _result(self, ok: bool, why: Optional[str], **ev) -> Dict[str, Any]:
        r = {"success": ok, "failure_reason": why, "facts": [], "entities": [], "evidence": [f"{k}={v}" for k, v in ev.items()]}
        self.last = dict(r, **ev)
        return r

    def execute(self, step: Dict[str, Any]) -> Dict[str, Any]:
        act, args = step.get("action"), step.get("args") or {}
        if act not in MOTION_ACTIONS:
            return self._result(False, f"go2 nav body: unsupported action {act!r}")
        self._cancel.clear()
        if act == "survey":
            client, goal, timeout = self.spin, self.spin_goal_builder(float(args["angle_rad"])), float(args.get("timeout_s", 90.0))
        else:
            client, goal, timeout = self.nav, self.goal_builder(list(args["pose_world"])), float(args.get("timeout_s", self.goal_timeout_s))
        if goal is None:
            return self._result(False, "no goal: world->map transform unknown")
        if not client.wait_for_server(timeout_sec=2.0):
            return self._result(False, "Nav2 action server unavailable")
        fut = client.send_goal_async(goal)
        t0 = self.clock()
        while not fut.done():
            if self._cancel.is_set() or self.clock() - t0 > 10.0:
                return self._result(False, "cancelled before acceptance" if self._cancel.is_set() else "goal not acknowledged")
            time.sleep(self.poll_s)
        h = fut.result()
        if not h.accepted:
            return self._result(False, "goal rejected by Nav2")
        self._handle = h
        res = h.get_result_async()
        try:
            while not res.done():
                if self._cancel.is_set():
                    h.cancel_goal_async()
                    return self._result(False, "cancelled", cmd_cancelled=True)
                if self.clock() - t0 > timeout:
                    h.cancel_goal_async()
                    return self._result(False, f"timeout after {timeout:.0f} s", cmd_cancelled=True)
                time.sleep(self.poll_s)
            st = res.result().status                       # action_msgs GoalStatus: 4 SUCCEEDED, 5 CANCELED, 6 ABORTED
            return self._result(st == 4, None if st == 4 else {5: "cancelled by Nav2 / scan_guard", 6: "aborted by Nav2"}.get(st, f"status {st}"),
                                status=st)
        finally:
            self._handle = None

    def safe_stop(self) -> Dict[str, Any]:
        """Cancel and wait for measured quiescence. {acknowledged, quiescent, speed, reason} (actuation.stop_status)."""
        self._cancel.set()
        h = self._handle
        if h is not None:
            h.cancel_goal_async()
        self.cancel_all()
        t0 = self.clock()
        speed = None
        while self.clock() - t0 < self.stop_timeout_s:
            tw = self.twist_source()
            if tw is not None:
                speed = self._speed(tw)
                if speed <= QUIESCENT_SPEED:
                    return {"acknowledged": True, "quiescent": True, "speed": speed, "reason": "goal cancelled, measured twist quiescent"}
            time.sleep(self.poll_s)
        return {"acknowledged": False, "quiescent": False if speed is not None else "unknown", "speed": speed,
                "reason": "no measured quiescence within the stop timeout" if speed is not None else "no estimator twist"}


def stop_in_flight(gate, why: str) -> Optional[bool]:
    """Stop the gate's in-flight command (journaled by the gate as 'stopped'); None if nothing was in flight.
    Uses the gate's own stop path (as actuation.safe_release does) so the stop and its ack are in the journal."""
    cmd = gate.in_flight
    if cmd is None:
        return None
    return gate._stop(cmd, why)
