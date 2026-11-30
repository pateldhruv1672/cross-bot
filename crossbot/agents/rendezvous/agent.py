"""G1 + Go2 rendezvous agent: ONE process per robot, its own planner context (Dhruv 2026-11-26 13:51, robot-centric 13:55).

    python -m crossbot.agents.rendezvous agent --robot go2 --executor go2_customer --live <host run dir> --ns <namespace> \
        --memory-env <neo4j.env> --out <dir> [--start-delay-s 30]
    python -m crossbot.agents.rendezvous post-goal --ns <namespace> --memory-env <neo4j.env> --meet table_b --then table_c

What a robot uses during the run (and nothing else):
  * its OWN pose estimate with uncertainty from its own controller (ready.json pose_estimate, e.g. Go2 leg-inertial
    odometry); a robot whose controller has no estimate yet uses the reported pose and the run result lists that fallback;
  * what the PARTNER robot published to the shared EventLog (rv_* events: telemetry, arrivals, proposals, gaps);
  * pack data (envs/coffee_lab/rendezvous.yaml: approach poses, nominal speeds, gap rule) and the occupancy map.
Simulator ground truth is never read here; the host writes it to <run>/scoring for after-run scoring only.

Coordination: both arrive at table `meet` independently; then each robot's planner (OpenRouter qwen/qwen3.5-35b-a3b,
reasoning on) proposes / accepts / counters leader, pace and destination through rv_proposal / rv_accept events; nobody
departs until both accepted the same proposal. On the shared leg the robots walk single file; separation is measured along
the leader's published route from both robots' published estimates; thresholds are widened by 2 x the combined sigma. The
trailing robot posts rv_gap; the leader's planner (short call, reasoning off) chooses a slowdown; the leader's local code
holds on a large gap or stale partner telemetry without waiting for a model, and resumes below the resume threshold.
The planner never sends per-tick velocities: it sets a pace; local code converts it into a speed factor for the controller.
"""
from __future__ import annotations

import argparse, json, math, os, sys, threading, time, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "envs" / "coffee_lab" / "rendezvous.yaml"
OR_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_data() -> dict:
    import yaml
    return yaml.safe_load(DATA.read_text(encoding="utf-8"))


def memory(ns: str, env_file: str):
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.memory.events import EventLog
    from crossbot.memory.canvas import SharedCanvas
    store = Neo4jStore.from_env(env_file)
    return store, EventLog(store, ns), SharedCanvas(store, ns)


# ------------------------------------------------------------------ geometry on the shared route
def route_len(P) -> float:
    P = np.asarray(P, float)
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0


def project_s(P, xy) -> float:
    """Arc length of the closest point of polyline P to xy."""
    P = np.asarray(P, float); q = np.asarray(xy, float); best, s0, out = 1e18, 0.0, 0.0
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a; L = float(np.linalg.norm(ab))
        u = 0.0 if L < 1e-9 else float(np.clip(np.dot(q - a, ab) / (L * L), 0.0, 1.0))
        d = float(np.linalg.norm(a + u * ab - q))
        if d < best:
            best, out = d, s0 + u * L
        s0 += L
    return out


def plan_route(start_xy, goal_xy, inflate_m: float):
    from crossbot.robots.g1 import carry_route as CR
    return [[round(float(x), 3), round(float(y), 3)] for x, y in CR.plan(start_xy, goal_xy, CR.load_map(inflate_m))]


# ------------------------------------------------------------------ the robot's own executor (file protocol)
class Executor:
    def __init__(self, live: Path, executor: str, robot: str):
        self.d, self.robot = Path(live) / executor, robot
        self.seq = int(time.time())

    def ready(self) -> dict:
        try:
            return json.loads((self.d / "ready.json").read_text(encoding="utf-8"))
        except Exception:
            return getattr(self, "_last_ready", {})        # mid-replace on Windows: use the previous snapshot
        finally:
            pass

    def pose(self) -> Optional[dict]:
        """OWN pose estimate: controller's pose_estimate (sensor odometry) if present, else its reported pose (fallback)."""
        r = self.ready()
        est = r.get("pose_estimate")
        if est:
            return {"x": est["x"], "y": est["y"], "yaw_deg": est["yaw_deg"], "sigma_xy_m": est.get("sigma_xy_m", 0.0),
                    "source": est.get("source"), "fallback": None, "t_wall": r.get("t_wall"), "sim_t": r.get("sim_t")}
        p = r.get("robot_pose_lab")
        if not p:
            return None
        yaw = p[3] if len(p) >= 4 else p[2]
        src = r.get("robot_pose_source") or r.get("pose_source") or "reported pose"
        return {"x": p[0], "y": p[1], "yaw_deg": yaw, "sigma_xy_m": 0.0, "source": src,
                "fallback": {"id": "POSE-SIM", "where": f"{self.robot} pose for rendezvous", "why": f"controller reports {src}; no sensor odometry"},
                "t_wall": r.get("t_wall"), "sim_t": r.get("sim_t")}

    def send(self, skill: str, params: dict) -> str:
        self.seq += 1; seq = f"{self.seq:012d}"
        (self.d / "cmd").mkdir(parents=True, exist_ok=True)
        tmp = self.d / "cmd" / f".{seq}.tmp"
        tmp.write_text(json.dumps({"seq": seq, "robot": self.robot, "skill": skill, "params": params}), encoding="utf-8")
        os.replace(tmp, self.d / "cmd" / f"{seq}.json")
        return seq

    def result(self, seq: str) -> Optional[dict]:
        p = self.d / "res" / f"{seq}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def set_speed(self, factor: float, why: str):
        tmp = self.d / ".speed.tmp"
        tmp.write_text(json.dumps({"factor": round(float(factor), 3), "by": self.robot, "why": why, "t": time.time()}), encoding="utf-8")
        os.replace(tmp, self.d / "speed.json")


# ------------------------------------------------------------------ planner calls (own context per robot)
class Planner:
    def __init__(self, robot: str, out: Path, fallbacks: Optional[Dict[str, dict]] = None):
        from crossbot.agents.team.core.planner import QwenPlanner
        self.robot, self.out = robot, out / "planner_calls"; self.out.mkdir(parents=True, exist_ok=True)
        self.qp = QwenPlanner(provider="openrouter")                 # pinned model, structured, fail closed
        self.n = 0
        self.fallbacks = fallbacks if fallbacks is not None else {}  # the agent's run fallbacks (PLANNER-TIMEOUT-RETRY rows)

    def _retry(self, kind: str, meta) -> None:
        """A dead connection retried once (core planner rules) is listed in the run's fallbacks, one row per retry."""
        rf = (meta or {}).get("retry_fallback")
        if rf:
            self.fallbacks[f"PLANNER-TIMEOUT-RETRY:{self.n:02d}_{kind}"] = {**rf, "robot": self.robot, "call": kind}

    def _save(self, kind, prompt, out, raw, dt, meta):
        self.n += 1
        (self.out / f"{self.n:02d}_{kind}.json").write_text(json.dumps({"robot": self.robot, "kind": kind, "latency_s": round(dt, 2), "prompt": prompt,
            "answer": out, "raw": raw, "meta": {k: v for k, v in (meta or {}).items() if k not in ("reasoning_content",)},
            "reasoning": (meta or {}).get("reasoning_content")}, indent=1, default=str), encoding="utf-8")

    def decide(self, prompt: str) -> dict:
        t = time.time()
        out, raw, dt = self.qp.ask_json(prompt, key="decision")
        self._save("negotiate", prompt, out, raw, time.time() - t, self.qp.last_meta)
        self._retry("negotiate", self.qp.last_meta)
        return (out or {}).get("decision") or {}

    def quick(self, prompt: str) -> dict:
        """Short call, reasoning OFF, small prompt (gap response). Same pinned model and routing, fail closed. Connect/idle
        timeouts and one labelled retry as the core planner (post_json); a second dead connection raises planner_unavailable."""
        from crossbot.agents.team.core.planner import OPENROUTER_MODEL, OPENROUTER_ROUTING, post_json
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not in this process environment")
        body = {"model": OPENROUTER_MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning": {"enabled": False},
                "provider": dict(OPENROUTER_ROUTING), "temperature": 0.7,
                "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object",
                    "properties": {"slowdown_frac": {"type": "number"}, "why": {"type": "string"}}, "required": ["slowdown_frac", "why"]}}}}
        t = time.time()
        doc, meta = post_json(OR_URL, body, {"Authorization": "Bearer " + key, "Content-Type": "application/json"}, "rendezvous.Planner.quick")
        txt = doc["choices"][0]["message"]["content"]
        out = json.loads(txt)
        self._save("gap_quick", prompt, out, txt, time.time() - t, {"usage": doc.get("usage"), "provider": doc.get("provider"), **meta})
        self._retry("gap_quick", meta)
        return out


# ------------------------------------------------------------------ the agent
class Agent:
    def __init__(self, a):
        self.a, self.robot = a, a.robot
        self.data = load_data()
        self.out = Path(a.out); self.out.mkdir(parents=True, exist_ok=True)
        self.store, self.log, self.canvas = memory(a.ns, a.memory_env)
        self.ex = Executor(Path(a.live), a.executor, a.robot)
        self.fallbacks: Dict[str, dict] = {}
        self.planner = Planner(a.robot, self.out, self.fallbacks)
        self.vmax = float(self.data["speeds_mps"][self.robot]); self.inflate = 0.35 if self.robot == "g1" else 0.30
        self.vmin = float((self.data.get("speeds_min_mps") or {}).get(self.robot, 0.0))
        self.peer = None; self.seen = 0; self.events: List[dict] = []
        self.phase, self.leg_route, self.ref_route, self.goal_tab = "init", None, None, None
        self.factor, self.agreed_factor = 1.0, 1.0
        self.journal_f = open(self.out / "journal.jsonl", "a", encoding="utf-8")
        self.stop_flag = False

    def j(self, kind, **kw):
        self.journal_f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **kw}, default=str) + "\n"); self.journal_f.flush()

    def pub(self, kind, payload):
        res = self.log.publish(kind, self.robot, payload={**payload, "robot": self.robot})
        self.j("published", event=kind, seq=res.get("seq"), payload=payload)
        return res

    def poll(self) -> List[dict]:
        ev = self.log.poll(self.robot, after_seq=self.seen, limit=500, include_all=True)
        for e in ev:
            self.seen = max(self.seen, int(e.get("seq") or 0))
        new = [e for e in ev if str(e.get("kind", "")).startswith("rv_")]
        self.events += new
        return new

    def peer_events(self, kind=None) -> List[dict]:
        return [e for e in self.events if e.get("producer") != self.robot and (kind is None or e.get("kind") == kind)
                and e.get("producer") != "operator"]

    def peer_tel(self) -> Optional[dict]:
        t = self.peer_events("rv_telemetry")
        return t[-1] if t else None

    def my_pose(self) -> dict:
        while True:
            p = self.ex.pose()
            if p is not None:
                if p.get("fallback"):
                    self.fallbacks[p["fallback"]["id"]] = p["fallback"]
                return p
            time.sleep(0.5)

    # ---- telemetry thread: own pose + along-route progress, ~1 Hz
    def telemetry(self):
        period = 1.0 / float(self.data.get("telemetry_hz", 1.0))
        while not self.stop_flag:
            try:
                p = self.ex.pose()
                if p is not None:
                    pay = {"pose": [p["x"], p["y"], p["yaw_deg"]], "sigma_xy_m": p["sigma_xy_m"], "pose_source": p["source"], "phase": self.phase,
                           "speed_factor": self.factor, "t_wall": time.time()}
                    if self.leg_route:
                        pay["d_goal_route_m"] = round(route_len(self.leg_route) - project_s(self.leg_route, pay["pose"][:2]), 3)
                    if self.ref_route:
                        pay["s_ref_m"] = round(project_s(self.ref_route, pay["pose"][:2]), 3)
                    self.log.publish("rv_telemetry", self.robot, payload={**pay, "robot": self.robot})
            except Exception as e:
                self.j("telemetry_error", error=f"{type(e).__name__}: {e}")
            time.sleep(period)

    # ---- walking
    def walk(self, table: str) -> dict:
        ap = self.data["approaches"][table][self.robot]
        p = self.my_pose()
        self.leg_route = plan_route([p["x"], p["y"]], ap[:2], self.inflate)
        params = {"target": table}
        if self.robot == "g1":
            params.update({"route": self.leg_route, "approach": ap})
        else:
            params["goal"] = ap
        seq = self.ex.send("navigate_to", params)
        self.j("command", seq=seq, params=params)
        return {"seq": seq, "approach": ap}

    def wait_result(self, seq, on_tick=None) -> dict:
        while True:
            r = self.ex.result(seq)
            if r is not None:
                return r
            self.poll()
            if on_tick:
                on_tick()
            time.sleep(0.5)

    def arrived(self, table, res):
        p = self.my_pose()
        pay = {"table": table, "pose": [p["x"], p["y"], p["yaw_deg"]], "sigma_xy_m": p["sigma_xy_m"], "pose_source": p["source"],
               "result_seq": res.get("seq"), "success": bool(res.get("success")), "failure_reason": res.get("failure_reason")}
        self.pub("rv_arrived", pay)
        if res.get("success"):
            self.canvas.g.assert_fact(self.robot, "arrived_at", table, time.time(), observer=self.robot, source=f"proprioception: {p['source']}")

    # ---- negotiation
    def agreement(self) -> Optional[dict]:
        props = {e["payload"]["id"]: e for e in self.events if e.get("kind") == "rv_proposal"}
        acc = {}
        for e in self.events:
            if e.get("kind") == "rv_accept":
                acc.setdefault(e["payload"]["proposal_id"], set()).add(e["producer"])
        for pid, e in props.items():
            if {self.robot, self.peer} <= (acc.get(pid, set()) | {e["producer"]}):
                return e["payload"]
        return None

    def negotiate(self, then_table: str, max_turns: int = 6) -> Optional[dict]:
        turn = 0
        while turn < max_turns:
            self.poll()
            ag = self.agreement()
            if ag:
                return ag
            mine = [e for e in self.events if e.get("producer") == self.robot and e.get("kind") in ("rv_proposal", "rv_accept")]
            theirs = [e for e in self.events if e.get("producer") == self.peer and e.get("kind") in ("rv_proposal", "rv_accept")]
            last_mine = max([int(e["seq"]) for e in mine] or [0]); last_theirs = max([int(e["seq"]) for e in theirs] or [0])
            if mine and last_mine >= last_theirs:           # my move is pending the partner's answer
                time.sleep(1.0); continue
            turn += 1
            d = self.planner.decide(self.negotiation_prompt(then_table))
            self.j("planner_decision", decision=d)
            act = d.get("action")
            if act in ("propose", "counter"):
                pid = f"{self.robot}-{int(time.time())}"
                self.pub("rv_proposal", {"id": pid, "leader": d.get("leader"), "follower": self.peer if d.get("leader") == self.robot else self.robot,
                                          "pace_mps": float(d.get("pace_mps") or 0.0), "destination": d.get("destination"),
                                          "replaces": d.get("proposal_id"), "why": d.get("why"), "cites": d.get("cites")})
            elif act == "accept" and d.get("proposal_id"):
                self.pub("rv_accept", {"proposal_id": d["proposal_id"], "why": d.get("why"), "cites": d.get("cites")})
            else:
                time.sleep(2.0)
        return self.agreement()

    def negotiation_prompt(self, then_table: str) -> str:
        p = self.my_pose(); tel = self.peer_tel()
        hist = [{"seq": e["seq"], "by": e["producer"], "kind": e["kind"], **{k: v for k, v in e["payload"].items() if k != "robot"}}
                for e in self.events if e.get("kind") in ("rv_proposal", "rv_accept", "rv_arrived")]
        return (f"You are the planner of robot {self.robot} (nominal walking speed {self.vmax} m/s). Your partner is robot {self.peer} "
                f"(nominal speed {self.data['speeds_mps'][self.peer]} m/s). Goal posted to both robots: after meeting at the customer at "
                f"{self.goal['meet']}, go TOGETHER, single file, to the customer at {then_table}; each robot stops at its own approach pose there.\n"
                f"Your own pose estimate: {[round(p['x'], 2), round(p['y'], 2), round(p['yaw_deg'], 1)]} (sigma {p['sigma_xy_m']} m, source {p['source']}).\n"
                f"Your partner's latest published telemetry: {json.dumps(tel['payload'] if tel else None, default=str)}.\n"
                f"Shared EventLog so far (arrivals, proposals, accepts; seq = event id): {json.dumps(hist, default=str)}\n"
                "Protocol: nobody departs until BOTH robots accepted the SAME proposal {leader, pace_mps, destination}. A proposal by you "
                "counts as your acceptance. You may propose, accept the partner's proposal (by its id), counter (a new proposal replacing one), "
                "or wait. The leader walks in front; the pace must be one both robots can hold. Cite the event seq numbers your decision relies on.\n"
                'Answer JSON: {"reasoning": "...", "decision": {"action": "propose|accept|counter|wait", "proposal_id": "<id when accepting or countering>", '
                '"leader": "<robot id>", "pace_mps": <number>, "destination": "<table id>", "cites": [<seq>], "why": "..."}}')

    # ---- shared leg
    def thresholds(self, sig_self, sig_peer):
        g = self.data["gap_rule"]; w = 2.0 * math.hypot(float(sig_self or 0.0), float(sig_peer or 0.0))
        return {"gap": g["gap_event_m"] + w, "hold": g["hold_m"] + w, "resume": g["resume_m"] + w, "widen_m": round(w, 3), "stale_s": g["stale_s"]}

    def shared_leg(self, ag: dict):
        then = ag["destination"]; leader = ag["leader"] == self.robot
        pace = float(ag["pace_mps"])
        self.agreed_factor = min(1.0, max(pace, self.vmin) / self.vmax) if pace > 0 else 1.0   # never below the tracked minimum
        self.factor = self.agreed_factor; self.ex.set_speed(self.factor, f"agreed pace {pace} m/s (proposal {ag['id']})")
        self.pub("rv_speed_change", {"factor": self.factor, "pace_mps": pace, "why": "agreed pace", "proposal_id": ag["id"]})
        gr = self.data["gap_rule"]
        if leader:
            p = self.my_pose()
            self.ref_route = plan_route([p["x"], p["y"]], self.data["approaches"][then][self.robot][:2], self.inflate)
            self.pub("rv_depart", {"role": "leader", "ref_route": self.ref_route, "proposal_id": ag["id"]})
        else:
            while True:                                  # follower: the leader's published route defines "along-route"
                self.poll()
                dep = self.peer_events("rv_depart")
                if dep:
                    self.ref_route = dep[-1]["payload"]["ref_route"]; break
                time.sleep(0.5)
            while True:                                  # wait until the leader is follow_start_m ahead (single file)
                self.poll(); tel = self.peer_tel(); p = self.my_pose()
                if tel and tel["payload"].get("s_ref_m") is not None:
                    sep = float(tel["payload"]["s_ref_m"]) - project_s(self.ref_route, [p["x"], p["y"]])
                    if sep >= gr["follow_start_m"]:
                        self.pub("rv_depart", {"role": "follower", "sep_m": round(sep, 3), "proposal_id": ag["id"]}); break
                time.sleep(0.5)
        self.phase = "leg2"
        w = self.walk(then)
        st = {"over": 0, "held": False, "slow": 0.0, "last_gap_seq": 0, "gap_sent_at": 0.0}

        def tick():
            p = self.ex.pose(); tel = self.peer_tel()
            if p is None or self.ref_route is None:
                return
            s_me = project_s(self.ref_route, [p["x"], p["y"]])
            fresh = tel is not None and time.time() - float(tel["payload"].get("t_wall") or 0) <= gr["stale_s"]
            th = self.thresholds(p["sigma_xy_m"], (tel or {}).get("payload", {}).get("sigma_xy_m"))
            s_peer = float(tel["payload"].get("s_ref_m") or 0.0) if tel else None
            sep = (s_me - s_peer) if (leader and s_peer is not None) else ((s_peer - s_me) if s_peer is not None else None)
            self.j("gap_check", sep=sep, fresh=fresh, th=th, s_me=round(s_me, 3), s_peer=s_peer)
            if not leader and [e for e in self.peer_events("rv_arrived") if e["payload"].get("table") == then]:
                if st["held"]:                           # leader stopped at its own table pose: walk on to my own pose
                    st["held"] = False; self.factor = self.agreed_factor; self.ex.set_speed(self.factor, "leader arrived at its pose")
                    self.pub("rv_resume", {"role": "follower", "why": "leader arrived", "factor": self.factor})
                return
            if not leader:
                # local spacing for the follower (no model): hold when too close behind the leader or its telemetry is stale
                if sep is not None and fresh and sep < gr["follow_min_m"] + th["widen_m"] and not st["held"]:
                    st["held"] = True; self.factor = 0.0; self.ex.set_speed(0.0, f"follower spacing: sep {sep:.2f} m")
                    self.pub("rv_hold", {"sep_m": round(sep, 3), "role": "follower", "thresholds": th})
                elif st["held"] and sep is not None and fresh and sep >= gr["follow_start_m"] + th["widen_m"] + 0.3:
                    st["held"] = False; self.factor = self.agreed_factor; self.ex.set_speed(self.factor, f"follower resume: sep {sep:.2f} m")
                    self.pub("rv_resume", {"sep_m": round(sep, 3), "role": "follower", "factor": self.factor})
                elif not fresh and not st["held"]:
                    st["held"] = True; self.factor = 0.0; self.ex.set_speed(0.0, "follower: leader telemetry stale")
                    self.pub("rv_hold", {"sep_m": sep, "role": "follower", "fresh": False})
                if sep is not None and fresh and sep > th["gap"]:
                    st["over"] += 1
                    grew = sep - st.get("gap_sent_sep", -1e9) >= 0.3
                    if st["over"] >= 2 and (grew or time.time() - st["gap_sent_at"] > 20.0):     # no repeat while unchanged
                        self.pub("rv_gap", {"sep_m": round(sep, 3), "thresholds": th, "telemetry_seq": tel["seq"]})
                        st["gap_sent_at"], st["gap_sent_sep"] = time.time(), sep
                else:
                    st["over"] = 0
                return
            # leader: local hold / resume without a model; a follower that has ended (rv_done) no longer constrains the leader
            if [e for e in self.peer_events("rv_done")]:
                if st["held"]:
                    st["held"] = False; self.factor = self.agreed_factor * (1.0 - st["slow"])
                    self.ex.set_speed(self.factor, "partner ended its task: walk on to my own pose")
                    self.pub("rv_resume", {"why": "partner ended", "factor": self.factor})
                return
            if (sep is not None and sep >= th["hold"]) or not fresh:
                if not st["held"]:
                    st["held"] = True; self.factor = 0.0
                    self.ex.set_speed(0.0, f"hold: sep {sep} m, fresh {fresh}")
                    self.pub("rv_hold", {"sep_m": sep, "fresh": fresh, "thresholds": th})
            elif st["held"] and sep is not None and sep < th["resume"] and fresh:
                st["held"] = False; self.factor = self.agreed_factor * (1.0 - st["slow"])
                self.ex.set_speed(self.factor, f"resume below {th['resume']} m")
                self.pub("rv_resume", {"sep_m": sep, "factor": self.factor})
            gaps = [e for e in self.peer_events("rv_gap") if int(e["seq"]) > st["last_gap_seq"]]
            if gaps:
                st["last_gap_seq"] = int(gaps[-1]["seq"])
                prompt = (f"Robot {self.robot}, leading robot {self.peer} single file at agreed pace {pace} m/s. Your follower reports an "
                          f"along-route gap {gaps[-1]['payload']['sep_m']} m (event seq {gaps[-1]['seq']}; gap threshold "
                          f"{gaps[-1]['payload']['thresholds']['gap']} m). Choose the fraction to slow down by (0 to 0.6; 0.3 is the default). "
                          'JSON {"slowdown_frac": <number>, "why": "<cite the event seq>"}')
                try:
                    q = self.planner.quick(prompt)
                    st["slow"] = max(0.0, min(0.6, float(q.get("slowdown_frac", 0.0))))
                except Exception as e:
                    self.j("quick_call_error", error=str(e)[:300]); raise
                if not st["held"]:
                    self.factor = self.agreed_factor * (1.0 - st["slow"]); self.ex.set_speed(self.factor, f"planner slowdown {st['slow']} (gap seq {gaps[-1]['seq']})")
                self.pub("rv_speed_change", {"factor": self.factor, "slowdown_frac": st["slow"], "why": q.get("why"), "gap_seq": gaps[-1]["seq"]})

        last = [0.0]

        def tick_rate():
            if time.time() - last[0] >= 1.0:
                last[0] = time.time(); tick()
        res = self.wait_result(w["seq"], on_tick=tick_rate)
        self.arrived(then, res)
        return res

    def run(self):
        threading.Thread(target=self.telemetry, daemon=True).start()
        try:
            self.phase = "wait_goal"
            while True:                                         # the goal is posted once, to both robots
                self.poll()
                g = [e for e in self.events if e.get("kind") == "rv_goal"]
                if g:
                    self.goal = g[-1]["payload"]; break
                time.sleep(0.5)
            self.peer = [r for r in self.goal["robots"] if r != self.robot][0]
            if self.a.start_delay_s:
                self.j("start_delay", s=self.a.start_delay_s); time.sleep(self.a.start_delay_s)
            self.phase = "leg1"
            w = self.walk(self.goal["meet"])
            res = self.wait_result(w["seq"])
            self.arrived(self.goal["meet"], res)
            if not res.get("success"):
                return self.finish("leg1_failed", res)
            self.phase = "wait_partner"
            t0 = time.time()
            while not [e for e in self.peer_events("rv_arrived") if e["payload"].get("table") == self.goal["meet"] and e["payload"].get("success")]:
                self.poll()
                done = [e for e in self.peer_events("rv_done") if e["payload"].get("outcome") != "done"]
                if done:
                    return self.finish("partner_failed", {"partner_outcome": done[-1]["payload"].get("outcome"), "event_seq": done[-1]["seq"]})
                time.sleep(0.5)
            self.j("partner_arrived", waited_s=round(time.time() - t0, 1))
            self.phase = "negotiate"
            ag = self.negotiate(self.goal["then"])
            if not ag:
                return self.finish("no_agreement", None)
            res2 = self.shared_leg(ag)
            return self.finish("done" if res2.get("success") else "leg2_failed", res2)
        except Exception:
            return self.finish("error", {"traceback": traceback.format_exc()[-2000:]})

    def finish(self, outcome, res):
        self.stop_flag = True; self.phase = outcome
        doc = {"robot": self.robot, "outcome": outcome, "result": res, "fallbacks": list(self.fallbacks.values()),
               "planner_calls": self.planner.n, "events_seen": len(self.events), "t": time.time()}
        (self.out / "agent_result.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
        try:
            self.pub("rv_done", {"outcome": outcome})
        except Exception:
            pass
        return doc


def post_goal(a):
    store, log, _ = memory(a.ns, a.memory_env)
    d = load_data()
    pay = {"meet": a.meet, "then": a.then, "robots": a.robots.split(","), "user_names": d["user_table_names"],
           "customers": d["customers"], "note": "navigation-only test: named tables, no Cosmos/SAM 3"}
    print(json.dumps(log.publish("rv_goal", "operator", payload=pay), default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("agent")
    for k in ("--robot", "--executor", "--live", "--ns", "--memory-env", "--out"):
        g.add_argument(k, required=True)
    g.add_argument("--start-delay-s", type=float, default=0.0)
    p = sub.add_parser("post-goal")
    for k in ("--ns", "--memory-env"):
        p.add_argument(k, required=True)
    p.add_argument("--meet", default="table_b"); p.add_argument("--then", default="table_c"); p.add_argument("--robots", default="g1,go2")
    a = ap.parse_args(argv)
    if a.cmd == "post-goal":
        return post_goal(a)
    print(json.dumps(Agent(a).run(), default=str)[:2000])


if __name__ == "__main__":
    main()
