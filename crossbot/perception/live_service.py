"""Continuous perception service: live RGB-D keyframes -> SAM 3 -> metric observations -> shared graph memory.

Runs for the whole mission (e.g. Go2 exploring while the xArm and G1 serve). It owns ingestion and identity only; WHERE
the robot goes is the exploration scheduler's job (integration workstream), which reads `status()` (health, lag) and
memory freshness (views, last_seen ages) and can pause/stop this service.

Behaviour:
  * latest-only input per sensor: frames that arrive while SAM 3 is busy replace the pending one (counted as dropped),
    so there is never a backlog and the processed frame is always recent;
  * keyframes: at most `max_rate_hz`, and only when the camera moved/turned enough or `revisit_s` passed (people can
    move in front of a parked robot);
  * every keyframe goes through the normal pipeline (geometry, association) and memory_bridge (map frame from TF at the
    colour stamp, unix stamps, ViewObservation negative evidence, people as the dynamic "person" type);
  * `graph.refresh_dynamic(now)` on a timer so people become last_seen without new views;
  * health: unhealthy when no keyframe reached memory for `health_timeout_s`, when processing lags the frame arrival
    by more than `max_lag_s`, or after `max_consecutive_errors` failures. The scheduler must treat unhealthy as
    "perception unavailable" (pause exploration; areas driven through are NOT seen);
  * control: pause / resume / stop. Paused frames are dropped, not queued.
Never ingests authored layout; never moves anything."""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .memory_bridge import ingest_frame_result
from .types import FrameRejected, RGBDFrame

STATUS_SCHEMA = "crossbot-perception/live-status-v1"


@dataclass
class LiveConfig:
    concepts: Sequence[str] = ()
    max_rate_hz: float = 1.0            # keyframe ceiling per sensor (SAM 3 image model ~0.5-2.5 s per frame on the GB10)
    min_move_m: float = 0.25            # camera translation that makes a new keyframe worthwhile
    min_turn_deg: float = 12.0          # camera rotation that makes a new keyframe worthwhile
    revisit_s: float = 3.0              # keyframe anyway after this long (dynamic objects in front of a parked robot)
    health_timeout_s: float = 6.0
    max_lag_s: float = 3.0
    max_consecutive_errors: int = 3
    refresh_dynamic_s: float = 1.0
    declared_identity: bool = False     # sim only: frame "world" == memory "map"; otherwise TF must give map frames
    clock_offset_s: Optional[float] = None   # sim-clock stamps -> unix; None = refuse sim stamps (memory_bridge rule)
    send_views: bool = True


@dataclass
class _Pending:
    frame: RGBDFrame
    arrived: float


class ContinuousPerception:
    def __init__(self, pipeline, graph=None, cfg: Optional[LiveConfig] = None, clock: Callable[[], float] = time.time,
                 status_sink: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.pipe, self.graph, self.cfg, self.clock = pipeline, graph, cfg or LiveConfig(), clock
        self.sink = status_sink
        self.state = "running"
        self.pending: Dict[str, _Pending] = {}
        self.last_kf: Dict[str, Dict[str, Any]] = {}
        self.bstate: Dict[str, Any] = {}
        self.started = clock()
        self.c = {"frames_in": 0, "dropped_superseded": 0, "dropped_paused": 0, "skipped_not_due": 0, "keyframes": 0,
                  "observations_sent": 0, "views_sent": 0, "frames_rejected": 0, "errors": 0}
        self.consecutive_errors = 0
        self.last_ingest_wall: Optional[float] = None
        self.last_frame_stamp: Optional[float] = None
        self.last_error: Optional[str] = None
        self.last_lag_s: Optional[float] = None
        self.lat: List[float] = []
        self.last_refresh = 0.0
        self.per_concept: Dict[str, int] = {}
        self.keyframe_hooks: List[Callable[[RGBDFrame], None]] = []   # e.g. FrontierScorer.add_frame
        self.per_robot: Dict[str, Dict[str, Any]] = {}   # robot_id -> {keyframes, errors, last_ingest, lag_s, last_error}

    # ------------------------------------------------------------------ input / control
    def offer(self, frame: RGBDFrame, arrived: Optional[float] = None):
        """Called by the source for every assembled frame (ROS callback / recording follower). Cheap; never blocks."""
        now = self.clock() if arrived is None else arrived
        self.c["frames_in"] += 1
        if self.state not in ("running", "degraded"):        # degraded keeps trying (recovers on the next success)
            self.c["dropped_paused"] += 1; return
        key = f"{frame.robot_id}/{frame.sensor_id}"
        if key in self.pending:
            self.c["dropped_superseded"] += 1
        self.pending[key] = _Pending(frame, now)

    def control(self, cmd: str) -> str:
        cmd = (cmd or "").strip().lower()
        if cmd == "pause" and self.state == "running":
            self.state = "paused"; self.c["dropped_paused"] += len(self.pending); self.pending.clear()
        elif cmd == "resume" and self.state in ("paused", "degraded"):
            self.state = "running"; self.consecutive_errors = 0
        elif cmd == "stop":
            self.state = "stopped"; self.pending.clear()
        self.emit()
        return self.state

    # ------------------------------------------------------------------ keyframe policy
    def _due(self, key: str, f: RGBDFrame) -> bool:
        last = self.last_kf.get(key)
        if last is None:
            return True
        dt = float(f.stamp_s) - last["stamp"]
        if dt < 1.0 / max(self.cfg.max_rate_hz, 1e-6):
            return False
        T = np.asarray(f.T_map_optical, float); L = last["T"]
        move = float(np.linalg.norm(T[:3, 3] - L[:3, 3]))
        cosang = (np.trace(L[:3, :3].T @ T[:3, :3]) - 1) / 2
        turn = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        return move >= self.cfg.min_move_m or turn >= self.cfg.min_turn_deg or dt >= self.cfg.revisit_s

    # ------------------------------------------------------------------ main step
    def step(self) -> Optional[Dict[str, Any]]:
        """Process at most one pending keyframe (oldest arrival first). Returns the per-frame report or None."""
        now = self.clock()
        if self.graph is not None and hasattr(self.graph, "refresh_dynamic") and now - self.last_refresh >= self.cfg.refresh_dynamic_s:
            try:
                self.graph.refresh_dynamic(now)
            except Exception as e:   # memory side problem: report, keep perceiving
                self.last_error = f"refresh_dynamic: {type(e).__name__}: {e}"[:300]
            self.last_refresh = now
        if self.state not in ("running", "degraded") or not self.pending:
            self.emit(); return None
        key = min(self.pending, key=lambda k: self.pending[k].arrived)
        p = self.pending.pop(key)
        f = p.frame
        self.last_frame_stamp = float(f.stamp_s)
        if not self._due(key, f):
            self.c["skipped_not_due"] += 1; self.emit(); return None
        t0 = self.clock()
        rep: Dict[str, Any] = {"key": key, "stamp_s": float(f.stamp_s), "arrived": p.arrived}
        pr = self.per_robot.setdefault(f.robot_id, {"keyframes": 0, "errors": 0, "consecutive_errors": 0, "last_ingest": None, "lag_s": None, "last_error": None})
        try:
            res = self.pipe.process(f, list(self.cfg.concepts))
            rep["detections"] = len(res.get("observations", []))
            if res.get("rejected"):
                self.c["frames_rejected"] += 1; rep["rejected"] = res["rejected"]
            elif self.graph is not None:
                off = self.cfg.clock_offset_s
                if off is None and f.clock == "sim" and (f.source or {}).get("wall") is not None:
                    off = float(f.source["wall"]) - float(f.stamp_s)        # recording: capture wall - sim per frame
                out = ingest_frame_result(self.graph, f, res, self.pipe.assoc, declared_identity=self.cfg.declared_identity,
                                          clock_offset_s=off, state=self.bstate, send_view=self.cfg.send_views)
                self.c["observations_sent"] += out["sent"]; self.c["views_sent"] += out["view"] is not None
                rep["memory"] = {k: out[k] for k in ("sent", "skipped", "unresolved")}
                if out.get("merges"):
                    rep["memory"]["merges"] = out["merges"]
            for o in res.get("observations", []):
                self.per_concept[o.concept] = self.per_concept.get(o.concept, 0) + 1
            self.c["keyframes"] += 1
            for hook in self.keyframe_hooks:
                try:
                    hook(f)
                except Exception as e:
                    self.last_error = f"keyframe hook: {type(e).__name__}: {e}"[:300]
            self.last_kf[key] = {"stamp": float(f.stamp_s), "T": np.asarray(f.T_map_optical, float).copy()}
            self.consecutive_errors = 0
            self.last_ingest_wall = self.clock()
            pr["keyframes"] += 1; pr["consecutive_errors"] = 0; pr["last_ingest"] = self.last_ingest_wall
            if self.state == "degraded":
                self.state = "running"
        except FrameRejected as e:
            self.c["frames_rejected"] += 1; rep["rejected"] = str(e); self.last_error = f"rejected: {e}"[:300]
        except Exception as e:
            self.c["errors"] += 1; self.consecutive_errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:300]; rep["error"] = self.last_error
            pr["errors"] += 1; pr["consecutive_errors"] += 1; pr["last_error"] = self.last_error
            rep["traceback"] = traceback.format_exc()[-1500:]
            if self.consecutive_errors >= self.cfg.max_consecutive_errors:
                self.state = "degraded"
        done = self.clock()
        self.last_lag_s = done - p.arrived
        pr["lag_s"] = self.last_lag_s
        self.lat.append(done - t0); self.lat = self.lat[-200:]
        rep["latency_s"] = round(done - t0, 3); rep["lag_s"] = round(self.last_lag_s, 3)
        self.emit()
        return rep

    # ------------------------------------------------------------------ status
    def healthy(self) -> bool:
        now = self.clock()
        if self.state != "running":
            return False
        if self.started is None:
            self.started = now
        ref = self.last_ingest_wall if self.last_ingest_wall is not None else self.started
        if now - ref > self.cfg.health_timeout_s:
            return False
        return not (self.last_lag_s is not None and self.last_lag_s > self.cfg.max_lag_s)

    def robot_healthy(self, robot_id: str) -> bool:
        """Health of ONE robot's own camera stream (its agent gates exploration on this, not on other robots)."""
        if self.state in ("paused", "stopped"):      # global degraded (another robot's stream failing) does not gate this robot
            return False
        pr = self.per_robot.get(robot_id)
        now = self.clock()
        ref = (pr or {}).get("last_ingest") or self.started or now
        if now - ref > self.cfg.health_timeout_s:
            return False
        if pr and pr["consecutive_errors"] >= self.cfg.max_consecutive_errors:
            return False
        return not (pr and pr["lag_s"] is not None and pr["lag_s"] > self.cfg.max_lag_s)

    def status(self) -> Dict[str, Any]:
        now = self.clock()
        lat = sorted(self.lat)
        st = {"schema": STATUS_SCHEMA, "t": round(now, 3), "state": self.state, "healthy": self.healthy(),
              "concepts": list(self.cfg.concepts), "counters": dict(self.c), "per_concept": dict(self.per_concept),
              "last_frame_stamp": self.last_frame_stamp,
              "last_ingest_age_s": None if self.last_ingest_wall is None else round(now - self.last_ingest_wall, 3),
              "lag_s": None if self.last_lag_s is None else round(self.last_lag_s, 3),
              "latency_s": {"p50": round(lat[len(lat) // 2], 3), "p95": round(lat[int(0.95 * (len(lat) - 1))], 3)} if lat else None,
              "robots": {r: {"healthy": self.robot_healthy(r), "keyframes": v["keyframes"], "errors": v["errors"],
                             "last_ingest_age_s": None if v["last_ingest"] is None else round(now - v["last_ingest"], 3),
                             "lag_s": None if v["lag_s"] is None else round(v["lag_s"], 3), "last_error": v["last_error"]}
                         for r, v in self.per_robot.items()},
              "last_error": self.last_error, "config": {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in asdict(self.cfg).items()}}
        if self.graph is not None and hasattr(self.graph, "is_dynamic") and hasattr(self.graph, "last_seen_age"):
            people = {}
            for eid, ent in getattr(self.graph, "entities", {}).items():
                try:
                    if self.graph.is_dynamic(eid) and eid in getattr(self.graph, "poses", {}):
                        ps = self.graph.poses[eid]
                        if ps.status == "merged":
                            continue
                        age = self.graph.last_seen_age(eid, now)
                        people[eid] = {"status": ps.status, "age_s": None if age is None else round(age, 2),
                                       "position": [round(float(v), 3) for v in ps.position]}
                except Exception:
                    continue
            st["people"] = people
        return st

    def emit(self):
        if self.sink is not None:
            try:
                self.sink(self.status())
            except Exception as e:
                self.last_error = f"status sink: {type(e).__name__}: {e}"[:300]


def file_status_sink(path: str, min_interval_s: float = 1.0):
    """Atomic JSON status file, rate-limited."""
    last = {"t": 0.0}

    def sink(st):
        if st["t"] - last["t"] < min_interval_s and st["state"] == "running":
            return
        last["t"] = st["t"]
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(st, fh, default=float)
        os.replace(tmp, path)
    return sink


def file_control_source(path: str):
    """Reads {"cmd": "pause|resume|stop", "seq": n} from a JSON file; returns new commands once."""
    seen = {"seq": None}

    def poll() -> Optional[str]:
        try:
            d = json.load(open(path))
        except Exception:
            return None
        if d.get("seq") == seen["seq"]:
            return None
        seen["seq"] = d.get("seq")
        return d.get("cmd")
    return poll
