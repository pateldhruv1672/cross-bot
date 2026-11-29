"""Stop-and-cancel when SLAM's input goes stale (Refs #8 #10; coordinator requirement 2026-11-12).

Why: slam_toolbox (2.8.4) stamps map->odom with the header of the LAST scan its laserCallback received
(+ transform_timeout). A scan gap therefore freezes map->odom; Nav2 aborted on that in live5/live6. `restamp_tf` would
hide the gap (map->odom stamped now + timeout, a stale correction used as if fresh), so it is OFF (params.py) and this
guard makes the gap a controlled stop instead of an abort or, worse, driving on a stale pose:

  * /scan freshness: now - header.stamp of the newest /scan (gaps AND latency count).
  * SLAM freshness:  now - (map->odom stamp - transform_timeout) = the newest scan slam_toolbox actually took. This also
    catches scans that reached /scan but not slam_toolbox (tf message-filter drops, a callback blocked in scan matching).
  * fail closed when map->odom is NEWER than every /scan (restamp_tf or a foreign map->odom publisher): then SLAM input
    cannot be verified.

Actions while not fresh (state != "ok"):
  * zero velocity: the guard publishes a heartbeat sensor_msgs/Range (`scan_guard/heartbeat`) stamped with the older of
    the two stamps; Nav2's collision_monitor (last stage before the robot) has it as a source with source_timeout =
    params.SCAN_STALE_STOP_S, so a stale or missing heartbeat is "invalid source" -> STOP. A dead guard is therefore
    also a stop (fail closed). collision_monitor's own /scan source covers /scan gaps independently.
  * cancel the goal: every active goal of the Nav2 actions (navigate_to_pose, navigate_through_poses,
    follow_waypoints, spin, backup, drive_on_heading) is cancelled while not fresh; nothing may stay active.
  * report: `scan_guard/state` (std_msgs/String JSON, latched) with state, ages, reason and counters, for mission
    runners and the exploration executor (resume only after `resume_after_s` of continuous freshness).

The decision logic (StaleScanGuard) is pure Python and unit-tested; main() is the ROS 2 node (launch_desc / shared_launch).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

GUARDED_ACTIONS = ("navigate_to_pose", "navigate_through_poses", "follow_waypoints", "spin", "backup", "drive_on_heading")


@dataclass
class GuardConfig:
    stale_after_s: float = 0.5             # = params.SCAN_STALE_STOP_S (collision_monitor source_timeout)
    resume_after_s: float = 1.0            # continuous freshness before state returns to "ok"
    slam_transform_timeout_s: float = 0.5  # = params.SLAM_TF_POSTDATE_S (slam_toolbox transform_timeout)
    restamp_margin_s: float = 0.05         # map->odom may not claim a scan newer than the newest /scan by more than this


@dataclass
class StaleScanGuard:
    cfg: GuardConfig = field(default_factory=GuardConfig)
    state: str = "waiting"                 # waiting (no data yet) | ok | stale
    scan_stamp: Optional[float] = None
    slam_stamp: Optional[float] = None
    fresh_since: Optional[float] = None
    stale_since: Optional[float] = None
    events: List[Dict] = field(default_factory=list)
    stale_events: int = 0
    max_scan_age_s: float = 0.0
    max_slam_age_s: float = 0.0
    stale_time_s: float = 0.0
    _last_eval: Optional[float] = None
    future_rejected: int = 0
    future_seen_t: Optional[float] = None

    def _future(self, s: float, now: Optional[float]) -> bool:
        """A stamp ahead of the clock (foreign / previous-session publisher, clock reset) is rejected, never kept:
        latest-wins storage must not be poisoned by one bogus message (live7: one map->odom at sim 419.5 while the
        simulation clock was at ~0)."""
        if now is not None and s > now + self.cfg.restamp_margin_s:
            self.future_rejected += 1
            self.future_seen_t = now
            return True
        return False

    def on_scan(self, stamp: float, now: Optional[float] = None):
        """Newest /scan header stamp (latest received wins, so a simulator restart / clock reset recovers)."""
        if not self._future(float(stamp), now):
            self.scan_stamp = float(stamp)

    def on_map_odom(self, stamp: float, now: Optional[float] = None):
        """map->odom TF stamp as published by slam_toolbox (restamp_tf must be false)."""
        s = float(stamp) - self.cfg.slam_transform_timeout_s
        if not self._future(s, now):
            self.slam_stamp = s

    def ages(self, now: float):
        sa = math.inf if self.scan_stamp is None else now - self.scan_stamp
        la = math.inf if self.slam_stamp is None else now - self.slam_stamp
        return sa, la

    def heartbeat_stamp(self) -> Optional[float]:
        """Stamp for the collision_monitor heartbeat: the older of the two inputs; None = publish nothing (stop)."""
        if self.scan_stamp is None or self.slam_stamp is None or self._restamp_suspect():
            return None
        return min(self.scan_stamp, self.slam_stamp)

    def _restamp_suspect(self) -> bool:
        return (self.scan_stamp is not None and self.slam_stamp is not None
                and self.slam_stamp > self.scan_stamp + self.cfg.restamp_margin_s)

    def evaluate(self, now: float) -> Dict:
        sa, la = self.ages(now)
        reasons = []
        if self.scan_stamp is None:
            reasons.append("no /scan received yet")
        elif sa > self.cfg.stale_after_s:
            reasons.append(f"/scan stale {sa:.2f} s")
        if self.slam_stamp is None:
            reasons.append("no map->odom from slam_toolbox yet")
        elif la > self.cfg.stale_after_s:
            reasons.append(f"slam_toolbox input stale {la:.2f} s")
        if self.slam_stamp is not None and now < self.slam_stamp - self.cfg.restamp_margin_s:
            reasons.append("map->odom claims a scan from the future")
        if self._restamp_suspect():
            reasons.append("map->odom newer than every /scan (restamp_tf or foreign publisher): SLAM input unverifiable")
        if self.future_seen_t is not None and 0.0 <= now - self.future_seen_t < 1.0:
            reasons.append("rejected a /scan or map->odom stamped ahead of the clock in the last 1 s (foreign publisher / clock reset)")
        fresh = not reasons
        transition = None
        if self._last_eval is not None and self.state == "stale":
            self.stale_time_s += max(0.0, now - self._last_eval)
        self._last_eval = now
        if fresh:
            self.fresh_since = now if self.fresh_since is None else self.fresh_since
            if self.state == "waiting" or (self.state == "stale" and now - self.fresh_since >= self.cfg.resume_after_s):
                transition = "recovered" if self.state == "stale" else "ready"
                self.state, self.stale_since = "ok", None
        else:
            self.fresh_since = None
            if self.state == "ok":
                self.state, self.stale_since, transition = "stale", now, "stale"
                self.stale_events += 1
        if self.state == "ok" and math.isfinite(sa):
            self.max_scan_age_s = max(self.max_scan_age_s, sa)
        if self.state == "ok" and math.isfinite(la):
            self.max_slam_age_s = max(self.max_slam_age_s, la)
        st = {"state": self.state, "fresh": fresh, "t": round(now, 3),
              "scan_age_s": None if not math.isfinite(sa) else round(sa, 3),
              "slam_age_s": None if not math.isfinite(la) else round(la, 3),
              "reason": "; ".join(reasons), "transition": transition, "stale_events": self.stale_events,
              "stale_time_s": round(self.stale_time_s, 3), "future_rejected": self.future_rejected}
        if transition:
            self.events.append({k: st[k] for k in ("t", "transition", "scan_age_s", "slam_age_s", "reason")})
        return st

    def must_cancel(self) -> bool:
        """No navigation goal may be active unless the inputs are verified fresh."""
        return self.state != "ok"


def heartbeat_range(msg_cls, stamp_s: float, frame: str, time_cls=None):
    """A Range far outside every collision polygon: it only carries freshness (one point at 50 m, inside min/max range)."""
    if time_cls is None:
        from builtin_interfaces.msg import Time as time_cls
    Time = time_cls
    m = msg_cls()
    sec = int(math.floor(stamp_s))
    m.header.stamp = Time(sec=sec, nanosec=min(999_999_999, int(round((stamp_s - sec) * 1e9))))
    m.header.frame_id = frame
    m.radiation_type = 1                      # INFRARED; irrelevant, a virtual source
    m.field_of_view = 0.0
    m.min_range, m.max_range, m.range = 0.0, 100.0, 50.0
    return m


def main(argv=None):  # pragma: no cover - ROS node, exercised by run_e2e (test world) and the live pilot
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from action_msgs.msg import GoalStatus, GoalStatusArray, GoalInfo
    from action_msgs.srv import CancelGoal
    from sensor_msgs.msg import LaserScan, Range
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    rclpy.init(args=argv)
    n = Node("scan_guard")
    dp = lambda k, v: n.declare_parameter(k, v).value
    cfg = GuardConfig(stale_after_s=float(dp("stale_after_s", 0.5)), resume_after_s=float(dp("resume_after_s", 1.0)),
                      slam_transform_timeout_s=float(dp("slam_transform_timeout_s", 0.5)))
    scan_topic, map_frame, odom_frame = dp("scan_topic", "/scan"), dp("map_frame", "map"), dp("odom_frame", "odom")
    base_frame, rate = dp("base_frame", "base_footprint"), float(dp("rate_hz", 20.0))
    event_log = dp("event_log", "")
    g = StaleScanGuard(cfg)
    stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
    clk = lambda: n.get_clock().now().nanoseconds * 1e-9
    n.create_subscription(LaserScan, scan_topic, lambda m: g.on_scan(stamp(m.header), clk()), qos_profile_sensor_data)

    def on_tf(msg):
        for t in msg.transforms:
            if t.header.frame_id.lstrip("/") == map_frame and t.child_frame_id.lstrip("/") == odom_frame:
                g.on_map_odom(stamp(t.header), clk())
    n.create_subscription(TFMessage, "/tf", on_tf, QoSProfile(depth=100))
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub_hb = n.create_publisher(Range, "scan_guard/heartbeat", 10)
    pub_st = n.create_publisher(String, "scan_guard/state", latched)
    status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    active: Dict[str, bool] = {a: False for a in GUARDED_ACTIONS}
    clients = {a: n.create_client(CancelGoal, f"{a}/_action/cancel_goal") for a in GUARDED_ACTIONS}
    last_cancel: Dict[str, float] = {}
    counters = {"cancel_requests": 0, "heartbeats": 0}
    LIVE = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING)

    def on_status(a):
        def cb(msg):
            active[a] = any(s.status in LIVE for s in msg.status_list)
        return cb
    for a in GUARDED_ACTIONS:
        n.create_subscription(GoalStatusArray, f"{a}/_action/status", on_status(a), status_qos)
    log = open(event_log, "a") if event_log else None
    last_pub = [-1e9]

    def tick():
        now = n.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0:
            return
        st = g.evaluate(now)
        hb = g.heartbeat_stamp()
        if hb is not None:
            pub_hb.publish(heartbeat_range(Range, hb, base_frame)); counters["heartbeats"] += 1
        if g.must_cancel():
            for a, on in active.items():
                if on and now - last_cancel.get(a, -1e9) > 0.5 and clients[a].service_is_ready():
                    req = CancelGoal.Request(); req.goal_info = GoalInfo()      # zero id + zero stamp = cancel ALL goals
                    clients[a].call_async(req); last_cancel[a] = now; counters["cancel_requests"] += 1
                    ev = {"t": round(now, 3), "event": "cancel", "action": a, "reason": st["reason"]}
                    n.get_logger().warning(f"scan_guard: cancel {a}: {st['reason']}")
                    if log:
                        log.write(json.dumps(ev) + "\n"); log.flush()
        if st["transition"]:
            n.get_logger().warning(f"scan_guard: {st['transition']} ({st['reason'] or 'inputs fresh'})")
            if log:
                log.write(json.dumps({"event": st["transition"], **st}) + "\n"); log.flush()
        if st["transition"] or now - last_pub[0] >= 0.2:
            st.update(counters, active=[a for a, on in active.items() if on], max_scan_age_ok_s=round(g.max_scan_age_s, 3),
                      max_slam_age_ok_s=round(g.max_slam_age_s, 3))
            pub_st.publish(String(data=json.dumps(st))); last_pub[0] = now

    n.create_timer(1.0 / rate, tick)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        if log:
            log.close()


if __name__ == "__main__":  # pragma: no cover
    main()
