#!/usr/bin/env python3
"""Go2 exploration executor node (ROS 2 Jazzy). The Go2's own loop: map + TF + perception health + VLM frontier
scores -> one Nav2 NavigateToPose goal at a time, initial in-place right sweep, pause/stop control. Every motion is a
Go2 skill executed through the robot-local ActuatorGate (crossbot.agent.actuation: single actuator owner, OS lock,
journaled intent/outcome) by crossbot.pilot.go2_nav_body.Go2Nav2Body, i.e. through Nav2 actions only (NavigateToPose,
Spin for the sweep). This node never publishes /cmd_vel: it is not a parallel commander.

  source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=44
  /usr/bin/python3 tools/pilot/go2_explore_node.py --out runs/explore/<run> [--frontier-source explore_lite]

Topics (defaults): /map (OccupancyGrid, SLAM or shared merge), TF world<-base_link, /perception/status (JSON, uses
robots.go2), /go2/perception/frontier_scores (JSON, async, never awaited), publishes /go2/explore/frontiers and
/go2/explore/status (JSON), listens on /go2/explore/control (pause|resume|stop|resurvey:<region>), sends goals to
the Nav2 action navigate_to_pose in the map frame (converted from world with TF, stamped 0 = latest transform), the
sweep as Nav2 Spin goals (right turns, collision-checked by Nav2), all through the gate (--gate-dir journal + lock). With --frontier-source explore_lite, frontiers come from m-explore-ros2 explore_lite
markers and a shadow NavigateToPose server absorbs explore_lite's own goals (it never moves the robot).
No ground truth is read. Same node for simulation and hardware; only the robot's adapters differ.
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from crossbot.pilot.exploration import ExplorationConfig, ExplorationScheduler, Grid, Region  # noqa: E402
from crossbot.pilot.explore_executor import ExecutorConfig, ExploreExecutor  # noqa: E402
from crossbot.pilot.frontier_adapter import frontiers_from_markers  # noqa: E402


def se2_from_tf(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return np.array([[math.cos(yaw), -math.sin(yaw), t.x], [math.sin(yaw), math.cos(yaw), t.y], [0, 0, 1.0]]), yaw


def load_regions(path):
    if not path:
        return []
    d = json.load(open(path))
    return [Region(r["id"], [tuple(p) for p in r["polygon"]], float(r.get("weight", 1.0))) for r in d.get("regions", d)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="go2")
    ap.add_argument("--world-frame", default="world")
    ap.add_argument("--map-frame", default="map")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--map-topic", default="/map")
    ap.add_argument("--nav-action", default="navigate_to_pose")
    ap.add_argument("--spin-action", default="spin")
    ap.add_argument("--odom", default="/odometry/filtered", help="estimator twist, used for the measured stop acknowledgement")
    ap.add_argument("--gate-dir", default="~/.crossbot/actuation", help="ActuatorGate state dir (per-robot lock + journal)")
    ap.add_argument("--perception-status", default="/perception/status")
    ap.add_argument("--scores", default="/go2/perception/frontier_scores")
    ap.add_argument("--frontiers-out", default="/go2/explore/frontiers")
    ap.add_argument("--status-out", default="/go2/explore/status")
    ap.add_argument("--control", default="/go2/explore/control")
    ap.add_argument("--frontier-source", choices=["builtin", "explore_lite"], default="builtin")
    ap.add_argument("--explore-lite-markers", default="/go2/explore_lite/explore/frontiers")
    ap.add_argument("--explore-lite-action", default="/go2/explore_lite/navigate_to_pose")
    ap.add_argument("--regions", default="", help="JSON {regions:[{id, polygon:[[x,y],...], weight}]} in world (revisits)")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-perception-gate", action="store_true", help="exploration without perception health (mapping only; nothing is marked seen)")
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--goal-timeout", type=float, default=120.0)
    ap.add_argument("--duration", type=float, default=0.0, help="sim seconds, 0 = until stop")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import threading
    import rclpy
    from rclpy.action import ActionClient, ActionServer, GoalResponse, CancelResponse
    from rclpy.duration import Duration
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from rclpy.time import Time
    from action_msgs.msg import GoalInfo
    from action_msgs.srv import CancelGoal
    from builtin_interfaces.msg import Duration as DurationMsg
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from nav2_msgs.action import NavigateToPose, Spin
    from std_msgs.msg import String
    import tf2_ros
    from crossbot.agent.actuation import ActuatorBusy, ActuatorGate
    from crossbot.pilot.go2_nav_body import Go2Nav2Body, stop_in_flight

    rclpy.init()
    n = Node("go2_explore_executor")
    n.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=30))
    tf2_ros.TransformListener(buf, n)
    S = {"grid_msg": None, "perception": None, "scores": {}, "markers": None, "ctl": [], "twist": None}
    map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    n.create_subscription(OccupancyGrid, a.map_topic, lambda m: S.__setitem__("grid_msg", m), map_qos)
    n.create_subscription(String, a.perception_status, lambda m: S.__setitem__("perception", json.loads(m.data)), 10)
    n.create_subscription(Odometry, a.odom, lambda m: S.__setitem__("twist", (m.twist.twist.linear.x, m.twist.twist.linear.y,
                                                                              m.twist.twist.angular.z)), 20)

    def on_scores(m):
        d = json.loads(m.data)
        if d.get("robot_id", a.robot) == a.robot:
            S["scores"].update(d.get("scores", {}))
    n.create_subscription(String, a.scores, on_scores, 10)
    n.create_subscription(String, a.control, lambda m: S["ctl"].append(m.data), 10)
    pub_front = n.create_publisher(String, a.frontiers_out, 10)
    pub_status = n.create_publisher(String, a.status_out, 10)
    nav = ActionClient(n, NavigateToPose, a.nav_action)
    spin = ActionClient(n, Spin, a.spin_action)
    cancels = {x: n.create_client(CancelGoal, f"{x}/_action/cancel_goal") for x in (a.nav_action, a.spin_action)}
    if a.frontier_source == "explore_lite":
        from visualization_msgs.msg import MarkerArray
        n.create_subscription(MarkerArray, a.explore_lite_markers, lambda m: S.__setitem__("markers", m), 10)
        S["shadow_goals"] = []

        def shadow_exec(gh):        # absorbs explore_lite's goal; never moves the robot
            S["shadow_goals"].append([gh.request.pose.pose.position.x, gh.request.pose.pose.position.y])
            while rclpy.ok() and not gh.is_cancel_requested and S["shadow_goals"] and len(S["shadow_goals"]) < 10_000:
                time.sleep(0.5)
                if gh.is_cancel_requested:
                    break
            gh.canceled() if gh.is_cancel_requested else gh.abort()
            return NavigateToPose.Result()
        ActionServer(n, NavigateToPose, a.explore_lite_action, execute_callback=shadow_exec,
                     goal_callback=lambda g: GoalResponse.ACCEPT, cancel_callback=lambda g: CancelResponse.ACCEPT)
    ex_ros = MultiThreadedExecutor(num_threads=4)
    ex_ros.add_node(n)
    threading.Thread(target=ex_ros.spin, daemon=True).start()

    def now_s():
        return n.get_clock().now().nanoseconds * 1e-9

    def lookup(parent, child):
        try:
            tf = buf.lookup_transform(parent, child, Time())
            return tf, now_s() - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9)
        except Exception:
            return None, math.inf

    def grid_world():
        m = S["grid_msg"]
        if m is None:
            return None
        tf, _ = lookup(a.world_frame, m.header.frame_id)
        if tf is None:
            return None
        T, _ = se2_from_tf(tf)
        data = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
        return Grid(data, m.info.resolution, (m.info.origin.position.x, m.info.origin.position.y), T)

    def goal_builder(world_pose):
        tf, _ = lookup(a.map_frame, a.world_frame)
        if tf is None:
            return None
        T, yaw0 = se2_from_tf(tf)
        x, y, yaw = world_pose
        p = T @ np.array([x, y, 1.0])
        ps = PoseStamped(); ps.header.frame_id = a.map_frame          # stamp 0: use the latest transform
        ps.pose.position.x, ps.pose.position.y = float(p[0]), float(p[1])
        q = yaw + yaw0
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(q / 2), math.cos(q / 2)
        g = NavigateToPose.Goal(); g.pose = ps
        return g

    def spin_goal_builder(angle):
        g = Spin.Goal(); g.target_yaw = float(angle); g.time_allowance = DurationMsg(sec=60)
        return g

    def cancel_all():
        for c in cancels.values():
            if c.service_is_ready():
                req = CancelGoal.Request(); req.goal_info = GoalInfo()   # zero id + stamp: every goal on the action
                c.call_async(req)

    body = Go2Nav2Body(nav, spin, goal_builder, spin_goal_builder, lambda: S["twist"], cancel_all, goal_timeout_s=a.goal_timeout)
    try:
        gate = ActuatorGate(a.robot, body, state_dir=a.gate_dir)
    except ActuatorBusy as e:
        print(f"refusing to start: {e} (one actuator owner per robot; exploration is a skill of that owner)", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(2)

    sched = ExplorationScheduler(ExplorationConfig(robot=a.robot), load_regions(a.regions))
    ex = ExploreExecutor(sched, ExecutorConfig(goal_timeout_s=a.goal_timeout), sweep=not a.no_sweep)
    W = {"thread": None, "result": None, "kind": None, "key": None, "consumed": True, "cmds": 0, "stops": []}
    log = open(os.path.join(a.out, "explore_events.jsonl"), "a")
    t_start = None

    def busy():
        return W["thread"] is not None and W["thread"].is_alive()

    def run_cmd(step, kind, key=None):
        W.update(result=None, kind=kind, key=key, consumed=False); W["cmds"] += 1

        def work():
            try:
                W["result"] = gate.execute(step)
            except Exception as e:                          # never let a failed command look like success
                W["result"] = {"success": False, "failure_reason": f"{type(e).__name__}: {e}"}
        W["thread"] = threading.Thread(target=work, daemon=True)
        W["thread"].start()
        log.write(json.dumps({"t": now_s(), "gate_cmd": step["action"], "target": step.get("target"), "args": step.get("args")}, default=float) + "\n")

    def stop(why):
        ack = stop_in_flight(gate, why)
        if ack is not None:
            W["stops"].append({"t": round(now_s(), 3), "why": why, "acked": ack})
            log.write(json.dumps({"t": now_s(), "gate_stop": why, "acked": ack, "detail": gate.last_stop}, default=str) + "\n")
        W["consumed"] = True

    period = 1.0 / a.rate
    last = 0.0
    while rclpy.ok():
        time.sleep(0.05)
        t = now_s()
        if t <= 0 or t - last < period:
            continue
        last = t
        t_start = t if t_start is None else t_start
        for c in S["ctl"]:
            try:
                sched.control(c, t)
            except Exception as e:
                log.write(json.dumps({"t": t, "control_error": str(e)}) + "\n")
        S["ctl"].clear()
        # result of the gate command that just finished
        if not busy() and not W["consumed"] and W["result"] is not None:
            W["consumed"] = True
            r = W["result"]
            log.write(json.dumps({"t": t, "gate_result": W["kind"], "key": W["key"], "success": r.get("success"),
                                  "reason": r.get("failure_reason"), "cmd_id": r.get("cmd_id")}, default=str) + "\n")
            if W["kind"] == "goal":
                p_ok = a.no_perception_gate or bool((S["perception"] or {}).get("robots", {}).get(a.robot, S["perception"] or {}).get("healthy"))
                ex.on_nav_result(t, bool(r.get("success")), p_ok, str(r.get("failure_reason") or "succeeded"))
        tf, age = lookup(a.world_frame, a.base_frame)
        pose = None
        if tf is not None:
            T, yaw = se2_from_tf(tf); pose = (T[0, 2], T[1, 2], yaw)
        grid = grid_world()
        perception = {"robots": {a.robot: {"healthy": True, "lag_s": 0.0}}} if a.no_perception_gate else S["perception"]
        fronts = None
        if a.frontier_source == "explore_lite" and S["markers"] is not None:
            ftf, _ = lookup(a.world_frame, S["markers"].markers[0].header.frame_id) if S["markers"].markers else (None, 0)
            fronts = frontiers_from_markers(S["markers"].markers, se2_from_tf(ftf)[0] if ftf else None) if ftf or not S["markers"].markers else None
        act = ex.tick(t, pose, age, grid, perception, frontiers=fronts, frontier_scores=S["scores"])
        if act.stop or act.cancel_goal:
            stop(act.status.get("why") or ("executor cancel (timeout)" if act.cancel_goal else "executor stop"))
        if act.spin_rad is not None and not busy():
            run_cmd({"action": "survey", "target": "sweep", "args": {"angle_rad": round(float(act.spin_rad), 4)}}, "survey")
        if act.send_goal is not None:
            if busy():
                stop("new goal while a command was in flight")
            run_cmd({"action": "explore_frontier", "target": act.goal_key, "args": {"pose_world": [float(v) for v in act.send_goal]}},
                    "goal", act.goal_key)
        if act.frontiers is not None:
            pub_front.publish(String(data=json.dumps({"stamp": t, "frame": a.world_frame, "robot_id": a.robot, "frontiers": act.frontiers})))
        act.status["robot_id"] = a.robot
        act.status["gate"] = {"in_flight": (gate.in_flight or {}).get("cmd_id"), "action": (gate.in_flight or {}).get("action"),
                              "commands": W["cmds"], "stops": len(W["stops"]), "last_stop": gate.last_stop,
                              "journal": gate.journal.path}
        pub_status.publish(String(data=json.dumps(act.status, default=str)))
        while ex.events:
            log.write(json.dumps(ex.events.pop(0), default=float) + "\n")
        log.flush()
        with open(os.path.join(a.out, "status.json"), "w") as f:
            json.dump(act.status, f, default=str)
        if sched.stopped or (a.duration and t - t_start > a.duration):
            break
    stop("executor exit")
    if W["thread"] is not None:
        W["thread"].join(timeout=5.0)
    gate.close()
    ex_ros.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
