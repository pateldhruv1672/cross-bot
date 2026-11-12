#!/usr/bin/env python
"""Continuous perception -> shared memory, for the whole mission (crossbot/perception/live_service.py).

Live ROS 2 (Spark, with ROS sourced; SAM 3 venv):
  source /opt/ros/jazzy/setup.bash && ~/Dhruv/envs/sam3/bin/python tools/perception/live_ingest.py --source ros \
      --rigs go2_front_d435i --env-pack coffee_lab --memory-ns <ns> --out runs/perception/live/<session>
  Status JSON: /perception/status (std_msgs/String, 1 Hz) and <out>/status.json. Control: /perception/control
  (std_msgs/String pause|resume|stop) or <out>/control.json {"cmd": ..., "seq": n}.

Recording played back in real time (tests the same service path; NOT live):
  ... live_ingest.py --source replay --path <pilot run> --cam go2_front_d435i --speed 1.0 [--detections-from <run>]
  --detections-from reuses saved SAM 3 masks of an earlier run (CPU only, for service tests); without it the real
  SAM 3 image model runs on every keyframe."""
import argparse
import json
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from crossbot.perception import ObjectAssociator, PerceptionPipeline, PipelineConfig  # noqa: E402
from crossbot.perception.live_service import ContinuousPerception, LiveConfig, file_control_source, file_status_sink  # noqa: E402


class SavedDetections:
    """Segmenter stand-in replaying an earlier run's SAM 3 masks by (sensor, frame idx). For service tests only."""
    name = "saved-sam3-masks"

    def __init__(self, run_dir):
        import cv2
        from crossbot.perception.types import Detection2D
        self.by = {}
        for l in open(os.path.join(run_dir, "memory_ingest.jsonl")):
            r = json.loads(l)
            if r.get("kind") != "observation":
                continue
            k = (r["sensor_id"], r["provenance"]["frame_source"]["idx"])
            self.by.setdefault(k, []).append((r, None))
        self.cv2, self.D = cv2, Detection2D
        self.current = None

    def segment(self, rgb, concepts):
        out = []
        for r, _ in self.by.get(self.current, []):
            if r["concept"] not in concepts:
                continue
            m = self.cv2.imread(r["refs"]["mask"], self.cv2.IMREAD_UNCHANGED) > 0
            out.append(self.D(r["concept"], r["score"], tuple(r["box_xyxy"]), m, None, None, "sam3-video(saved)"))
        return out


def concepts_of(a):
    if a.concepts:
        return [c.strip() for c in a.concepts.split(",") if c.strip()]
    from crossbot.core.envpack import load_envpack
    return load_envpack(a.env_pack).concept_vocabulary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["ros", "replay"], required=True)
    ap.add_argument("--path", help="replay: crossbot-pilot/v1 run dir")
    ap.add_argument("--cam", default="go2_front_d435i")
    ap.add_argument("--rigs", default="go2_front_d435i", help="ros: comma list of rig sensor ids from configs/perception/cameras.yaml")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--env-pack", default="coffee_lab")
    ap.add_argument("--concepts", default="")
    ap.add_argument("--max-rate", type=float, default=1.0)
    ap.add_argument("--memory-ns", default="")
    ap.add_argument("--memory-env", default="~/.config/crossbot/neo4j.env")
    ap.add_argument("--sim-world-is-map", action="store_true")
    ap.add_argument("--sim-epoch-unix", type=float, default=None,
                    help="rigs with clock: sim (stamps are /clock sim time): unix time of sim t=0, e.g. the pilot's "
                         "created_wall. Memory time is then epoch + sim time, and the service clock follows /clock.")
    ap.add_argument("--detections-from", default="")
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-artifacts", action="store_true")
    ap.add_argument("--frontier-scoring", action="store_true",
                    help="ros: answer /<frontier-robot>/explore/frontiers (String JSON) on /<frontier-robot>/perception/frontier_scores")
    ap.add_argument("--frontier-timeout", type=float, default=8.0)
    ap.add_argument("--frontier-robot", default="go2",
                    help="exploring robot: scores only with its own keyframes; topics /<robot>/explore/frontiers -> /<robot>/perception/frontier_scores")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    concepts = concepts_of(a)

    seg = SavedDetections(os.path.expanduser(a.detections_from)) if a.detections_from else None
    if seg is None:
        from crossbot.perception.segmenter_sam3 import Sam3ImageSegmenter
        seg = Sam3ImageSegmenter()
    graph = None
    if a.memory_ns:
        from crossbot.memory.graph import MemoryGraph
        from crossbot.memory.store_neo4j import Neo4jStore
        graph = MemoryGraph(Neo4jStore.from_env(os.path.expanduser(a.memory_env)), a.memory_ns)
    prov = {"segmenter": getattr(seg, "name", "?"), "service": "live_ingest", "source": a.source}
    pipe = PerceptionPipeline(segmenter=seg, associator=ObjectAssociator(),
                              cfg=PipelineConfig(save_artifacts=a.save_artifacts, out_dir=os.path.join(a.out, "frames") if a.save_artifacts else None,
                                                 provenance=prov))
    cfg = LiveConfig(concepts=concepts, max_rate_hz=a.max_rate, declared_identity=a.sim_world_is_map)
    sinks = [file_status_sink(os.path.join(a.out, "status.json"))]
    ctl_file = file_control_source(os.path.join(a.out, "control.json"))
    log = open(os.path.join(a.out, "keyframes.jsonl"), "a")

    def sink(st):
        for s in sinks:
            s(st)
    svc = ContinuousPerception(pipe, graph, cfg, status_sink=sink)
    t_end = time.time() + a.duration_s if a.duration_s else None

    def handle(rep):
        if rep is not None:
            rep.pop("traceback", None) if "error" not in rep else None
            log.write(json.dumps(rep, default=float) + "\n"); log.flush()

    if a.source == "replay":
        from crossbot.perception.adapters.recordings import iter_pilot_frames
        gen = iter_pilot_frames(os.path.expanduser(a.path), a.cam)
        nxt = next(gen, None)
        t0 = time.time(); sim0 = nxt.stamp_s if nxt is not None else 0.0
        if a.speed != 1.0 and graph is not None:
            raise SystemExit("memory ingest from a replay needs --speed 1.0 (stamps are re-based to the replay wall clock)")
        # replay = a live session starting now: memory stamps are re-based to the replay wall clock so ages, staleness
        # and health are measured on one clock; the original capture wall time stays in each record's provenance.
        cfg.clock_offset_s = t0 - sim0
        while True:
            now = time.time()
            while nxt is not None and t0 + (nxt.stamp_s - sim0) / a.speed <= now:
                svc.offer(nxt, arrived=t0 + (nxt.stamp_s - sim0) / a.speed)
                nxt = next(gen, None)
            c = ctl_file()
            if c:
                svc.control(c)
            if svc.state == "stopped" or (t_end and now > t_end):
                break
            if seg is not None and isinstance(seg, SavedDetections) and svc.pending:
                k = min(svc.pending, key=lambda k: svc.pending[k].arrived)
                seg.current = (svc.pending[k].frame.sensor_id, svc.pending[k].frame.source["idx"])
            rep = svc.step(); handle(rep)
            if nxt is None and not svc.pending:
                break
            if rep is None:
                time.sleep(0.01)
    else:
        import rclpy
        from std_msgs.msg import String
        import yaml
        from crossbot.perception.adapters.ros_live import make_ros2_node, rigs_from_config
        rclpy.init()
        allr = rigs_from_config(yaml.safe_load(open(os.path.join(REPO, "configs/perception/cameras.yaml"))))
        want = [s.strip() for s in a.rigs.split(",")]
        rigs = [r for r in allr if r.sensor_id in want]
        if not rigs:
            raise SystemExit(f"no rig in {want}; configured: {[r.sensor_id for r in allr]}")
        node, asm = make_ros2_node(rigs, lambda f: svc.offer(f))
        pub = node.create_publisher(String, "/perception/status", 10)
        cmds = []
        node.create_subscription(String, "/perception/control", lambda m: cmds.append(m.data), 10)
        last_pub = {"t": 0.0}

        def ros_sink(st):
            if st["t"] - last_pub["t"] >= 1.0:
                st = dict(st); st["assemblers"] = {k: v.stats for k, v in asm.items()}
                pub.publish(String(data=json.dumps(st, default=float))); last_pub["t"] = st["t"]
        sinks.append(ros_sink)
        if any(r.clock == "sim" for r in rigs):
            # Simulator time (often slower than real time): memory time = epoch + sim time, and the service clock
            # (health, lag, last_seen ages) follows /clock so every age is in simulated seconds.
            if a.sim_epoch_unix is None:
                raise SystemExit("rigs stamp with sim time: pass --sim-epoch-unix (the pilot's created_wall)")
            from rosgraph_msgs.msg import Clock
            simnow = {"t": None}
            node.create_subscription(Clock, "/clock", lambda m: simnow.__setitem__("t", m.clock.sec + m.clock.nanosec * 1e-9), 10)
            cfg.clock_offset_s = a.sim_epoch_unix
            svc.clock = lambda: a.sim_epoch_unix + (simnow["t"] if simnow["t"] is not None else 0.0)
            svc.started = None
        if a.frontier_scoring:
            from crossbot.perception.frontier_scoring import FrontierScorer, FrontierScoringConfig
            from crossbot.vlm import OpenAICompatibleVLM
            scorer = FrontierScorer(OpenAICompatibleVLM(timeout=a.frontier_timeout + 2), FrontierScoringConfig(
                targets=list(concepts), environment=a.env_pack.replace("_", " "), timeout_s=a.frontier_timeout,
                robots=(a.frontier_robot,)))
            svc.keyframe_hooks.append(scorer.add_frame)
            fpub = node.create_publisher(String, f"/{a.frontier_robot}/perception/frontier_scores", 10)
            busy = {"on": False}

            def on_frontiers(m):
                if busy["on"]:                      # one request at a time; the executor re-sends with its next decision
                    return
                try:
                    req = json.loads(m.data)
                except Exception:
                    return
                busy["on"] = True

                def work():
                    try:
                        out = scorer.score(req.get("frontiers", []), request_stamp=req.get("stamp"))
                        out["stamp"] = (svc.clock() - cfg.clock_offset_s) if cfg.clock_offset_s else req.get("stamp")
                        out["frame"] = req.get("frame", "world")
                        fpub.publish(String(data=json.dumps(out, default=float)))
                        log.write(json.dumps({"frontier_scores": out}, default=float) + "\n"); log.flush()
                    finally:
                        busy["on"] = False
                threading.Thread(target=work, daemon=True).start()
            node.create_subscription(String, f"/{a.frontier_robot}/explore/frontiers", on_frontiers, 10)
        from rclpy.executors import MultiThreadedExecutor
        ex = MultiThreadedExecutor(); ex.add_node(node)
        th = threading.Thread(target=ex.spin, daemon=True); th.start()
        try:
            while rclpy.ok():
                while cmds:
                    svc.control(cmds.pop(0))
                c = ctl_file()
                if c:
                    svc.control(c)
                if svc.state == "stopped" or (t_end and time.time() > t_end):
                    break
                rep = svc.step(); handle(rep)
                if rep is None:
                    time.sleep(0.02)
        finally:
            svc.control("stop")
            ex.shutdown(); node.destroy_node(); rclpy.shutdown()
    svc.state = "stopped" if svc.state != "stopped" else svc.state
    final = svc.status()
    json.dump(final, open(os.path.join(a.out, "status.json"), "w"), indent=1, default=float)
    print("LIVE_DONE", json.dumps({k: final[k] for k in ("state", "counters", "lag_s", "latency_s", "per_concept")}, default=float))
    if graph is not None and getattr(graph, "store", None) is not None:
        graph.store.close()


if __name__ == "__main__":
    main()
