"""Formation monitor (core, one per robot team; Dhruv 2026-11-26): runs in parallel with every walk step of its own robot.

* Publishes walk_intent (where this walk will stop) so other robots' safety agents keep their clearance disks off it.
* On the shared leg of a meet_at_guest (leader) / accompany (follower) task, publishes own pose telemetry (~1 Hz, from the
  robot's OWN executor estimate: pose_estimate with sigma when the body has sensor odometry, else its reported pose, labelled)
  and keeps the single-file spacing from the PARTNER's published telemetry only:
    follower: holds locally while closer than follow_min (+ widening); posts formation_gap after two fresh updates above gap_event;
    leader:   holds locally at >= hold or on stale partner telemetry, resumes below resume; on a gap event its planner chooses a
              slowdown (short call). Every threshold is widened by the combined reported sigma.
  Spacing changes go to the robot's own executor as <live>/<executor>/speed.json (the host relays them to its controller).
Never decides what to do next: the planner does. Numbers come from envs/<pack>/rendezvous.yaml gap_rule (pack data)."""
from __future__ import annotations

import json, math, os, time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .agents import Agent

WALK = ("navigate_to", "carry", "go_to_safe_area")


def live_exec_dir(robot: str) -> Optional[Path]:
    d, routes = os.environ.get("CROSSBOT_LIVE_DIR"), os.environ.get("CROSSBOT_LIVE_ROUTES")
    if not d or not routes:
        return None
    ex = dict(x.split("=", 1) for x in routes.split(",") if "=" in x).get(robot)
    return Path(d) / ex if ex else None


class FormationMonitor(Agent):
    def __init__(self, spec, ctx):
        super().__init__(spec, ctx)
        self.d = live_exec_dir(ctx.robot)
        try:
            self.rz = yaml.safe_load(ctx.pack.path("rendezvous.yaml").read_text()) or {}
        except Exception:
            self.rz = {}
        self.g = dict(self.rz.get("gap_rule") or {})
        self.seen = 0
        self.tel: Dict[str, dict] = {}
        self.gaps: list = []

    # ---- own body interface ----
    def ready(self) -> dict:
        try:
            return json.loads((self.d / "ready.json").read_text(encoding="utf-8")) if self.d else {}
        except Exception:
            return {}

    def own_pose(self) -> Optional[dict]:
        r = self.ready()
        est = r.get("pose_estimate")
        if est:
            return {"xy": [est["x"], est["y"]], "yaw": est.get("yaw_deg"), "sigma": float(est.get("sigma_xy_m") or 0.0), "source": est.get("source")}
        p = r.get("robot_pose_lab")
        if p:
            self.ctx.fallback("POSE-REPORTED", f"{self.name} telemetry", f"{self.ctx.robot} has no sensor pose estimate; telemetry uses its reported pose ({r.get('robot_pose_source') or r.get('pose_source')})")
            return {"xy": [p[0], p[1]], "yaw": p[-1], "sigma": 0.0, "source": r.get("robot_pose_source") or r.get("pose_source")}
        return None

    def set_speed(self, f: float, why: str):
        if not self.d:
            return
        tmp = self.d / ".speed.tmp"
        tmp.write_text(json.dumps({"factor": round(float(f), 3), "by": self.ctx.robot, "why": why, "t": time.time()}), encoding="utf-8")
        os.replace(tmp, self.d / "speed.json")
        self.ctx.journal("formation_speed", factor=round(float(f), 3), why=why)

    def pub(self, kind, payload):
        try:
            return self.ctx.log.publish(kind, self.ctx.robot, payload={**payload, "robot": self.ctx.robot})
        except Exception as e:
            self.ctx.journal("formation_publish_error", kind=kind, error=str(e)[:200])

    def poll(self):
        try:
            for e in self.ctx.log.poll_all(after_seq=self.seen, limit=500):
                self.seen = max(self.seen, int(e.get("seq") or 0))
                if e.get("producer") == self.ctx.robot:
                    continue
                k = e.get("kind")
                if k == "formation_telemetry":
                    self.tel[e.get("producer")] = {**(e.get("payload") or {}), "_rx": time.time(), "seq": e.get("seq")}
                elif k == "formation_gap":
                    self.gaps.append(e)
        except Exception as e:
            self.ctx.journal("formation_poll_error", error=str(e)[:200])

    # ---- role on the shared leg ----
    def role(self, state, step):
        t = state.get("task") or {}
        env = dict(t.get("env") or {}); kind = t.get("kind")
        tgt = (step.get("params") or {}).get("target") or (step.get("params") or {}).get("dest")
        if kind == "accompany" and tgt == env.get("then"):
            return "follower", env.get("leader")
        if kind == "meet_at_guest" and tgt == env.get("then"):
            partner = None
            for x in self.ctx.log.tasks():
                p = (x.get("payload") or {})
                if "accompany" in (p.get("kind"), x.get("task_kind")) and (p.get("params") or {}).get("leader") == self.ctx.robot \
                        and x.get("claimed_by") and x.get("status") not in ("failed", "released", "rejected", "expired"):
                    partner = x.get("claimed_by")
            return ("leader", partner) if partner else (None, None)
        return None, None

    def run(self, state):
        step = dict(state.get("step") or {})
        if step.get("skill") not in WALK:
            return {"route": [self.visit("no walk in this step")]}
        from . import clearance as CL
        xy, how = None, None
        try:
            from .agents import SafetyNode
            xy, how = SafetyNode._target_xy(self, step)
        except Exception:
            pass
        if xy:
            self.pub("walk_intent", {"target": (step.get("params") or {}).get("target"), "xy": xy, "how": how})
        role, partner = self.role(state, step)
        if role is None or self.d is None:
            if self.d is not None and float((json.loads((self.d / "speed.json").read_text()) if (self.d / "speed.json").exists() else {"factor": 1}).get("factor", 1)) != 1.0:
                self.set_speed(1.0, "not on a shared leg: own nominal pace")
            n = self.broadcast_while_walking(state) if self.d is not None else 0
            return {"route": [self.visit(f"walk intent published ({how}); not on a shared leg; {n} pose broadcasts")]}
        return self.formation(state, step, role, partner)

    def broadcast_while_walking(self, state, max_s: float = 1800.0) -> int:
        """Every walk: publish the robot's own pose ~1 Hz so other robots know where it is (e.g. the Go2 camera agent must not
        register a walking humanoid as a seated guest: run fs_1126_f)."""
        per = 1.0 / float(self.rz.get("telemetry_hz", 1.0)); t0, seen, n = time.time(), False, 0
        while time.time() - t0 < max_s:
            busy = bool(self.ready().get("busy")); seen = seen or busy
            if (seen and not busy) or (not seen and time.time() - t0 > 20):
                break
            p = self.own_pose()
            if p:
                self.pub("formation_telemetry", {"xy": [round(p["xy"][0], 3), round(p["xy"][1], 3)], "sigma_xy_m": round(p["sigma"], 3),
                                                 "role": "solo", "task": (state.get("task") or {}).get("task_id"), "pose_source": p["source"]})
                n += 1
            time.sleep(per)
        return n

    def formation(self, state, step, role, partner):
        g = self.g
        sp = self.rz.get("speeds_mps") or {}; spmin = self.rz.get("speeds_min_mps") or {}
        me = self.ctx.robot
        own_v, partner_v = float(sp.get(me, 0.3)), float(sp.get(partner, 0.3)) if partner else 0.3
        pace = min(own_v, partner_v) if role == "follower" else own_v
        base = max(pace / own_v, float(spmin.get(me, 0.0)) / own_v) if own_v else 1.0
        factor, held, slow, fresh_gap, n_tel = base, False, 0.0, 0, 0
        stale_s = float(g.get("stale_s", 3.0)); per = 1.0 / float(self.rz.get("telemetry_hz", 1.0))
        started, busy_seen, t_end = time.time(), False, time.time() + 1800
        self.set_speed(0.0 if role == "follower" else base, f"{role} on the shared leg: " + ("wait until the leader is ahead" if role == "follower" else "agreed pace"))
        held = role == "follower"
        last_gap = 0.0
        while time.time() < t_end:
            r = self.ready()
            busy = bool(r.get("busy"))
            busy_seen = busy_seen or busy
            if (busy_seen and not busy) or (not busy_seen and time.time() - started > 20):
                break
            me_p = self.own_pose()
            if me_p:
                self.pub("formation_telemetry", {"xy": [round(me_p["xy"][0], 3), round(me_p["xy"][1], 3)], "sigma_xy_m": round(me_p["sigma"], 3),
                                                 "role": role, "task": (state.get("task") or {}).get("task_id"), "pose_source": me_p["source"]})
                n_tel += 1
            self.poll()
            tp = self.tel.get(partner)
            fresh = bool(tp) and (time.time() - tp["_rx"]) <= stale_s
            if me_p and tp:
                sep = math.dist(me_p["xy"], tp["xy"]); widen = me_p["sigma"] + float(tp.get("sigma_xy_m") or 0.0)
            else:
                sep, widen = None, 0.0
            if role == "follower":
                lim = float(g.get("follow_min_m", 1.0)) + widen
                if partner and tp and tp.get("done"):
                    if held:
                        held = False; self.set_speed(base, "leader arrived: walk on to my own stopping point")
                elif sep is None or not fresh or sep < lim:
                    if not held:
                        held = True; self.set_speed(0.0, f"hold: {'no fresh leader telemetry' if not fresh else f'{sep:.2f} m < {lim:.2f} m behind the leader'}")
                else:
                    if held:
                        held = False; self.set_speed(base, f"leader {sep:.2f} m ahead: follow at matched pace")
                    if sep > float(g.get("gap_event_m", 1.5)) + widen:
                        fresh_gap += 1
                        if fresh_gap >= 2 and time.time() - last_gap > 10:
                            self.pub("formation_gap", {"sep_m": round(sep, 2), "threshold_m": round(float(g.get("gap_event_m", 1.5)) + widen, 2), "leader": partner})
                            last_gap = time.time(); fresh_gap = 0
                    else:
                        fresh_gap = 0
            else:   # leader
                hold_m = float(g.get("hold_m", 2.0)) + widen; res_m = float(g.get("resume_m", 1.0)) + widen
                if not fresh or (sep is not None and sep >= hold_m):
                    if not held:
                        held = True; self.set_speed(0.0, "hold: " + ("partner telemetry stale" if not fresh else f"{sep:.2f} m >= {hold_m:.2f} m"))
                elif held and sep is not None and sep < res_m:
                    held = False; self.set_speed(factor, f"resume: {sep:.2f} m < {res_m:.2f} m")
                if self.gaps:
                    ev = self.gaps.pop(0); self.gaps.clear()
                    frac = self.decide_slowdown(ev, sep)
                    slow = max(slow, frac); factor = max(base * (1.0 - slow), float(spmin.get(me, 0.0)) / own_v if own_v else 0.0)
                    if not held:
                        self.set_speed(factor, f"gap event seq {ev.get('seq')}: planner slowdown {frac:.2f}")
            time.sleep(per)
        me_p = self.own_pose()
        self.pub("formation_telemetry", {"xy": me_p["xy"] if me_p else None, "sigma_xy_m": me_p["sigma"] if me_p else None, "role": role, "done": True})
        self.set_speed(1.0, "shared leg finished")
        return {"route": [self.visit(f"{role} with {partner}: {n_tel} telemetry updates, final hold={held}, slowdown={slow:.2f}")]}

    def decide_slowdown(self, ev, sep) -> float:
        """The leader's own planner chooses the slowdown (short call, no reasoning trace); default from pack on failure (listed)."""
        dflt = float(self.g.get("slowdown_default", 0.3))
        p = getattr(self.ctx, "planner", None)
        if p is None:
            self.ctx.fallback("FORM-SLOW", f"{self.name}", "no planner in this run: pack default slowdown")
            return dflt
        prompt = (f"You are the {self.ctx.robot} robot leading a single-file walk. Your follower reported a gap: {json.dumps(ev.get('payload'))}. "
                  f"Current separation {sep} m. Choose how much to slow down (fraction 0.1-0.5 of your current pace) so it can catch up "
                  'without stopping. Answer ONLY JSON {"slowdown": <fraction>, "why": "<one sentence>"}')
        try:
            txt, _ = p.ask(prompt)
            if "===== ANSWER =====" in txt:
                txt = txt.split("===== ANSWER =====", 1)[1]
            s, e = txt.find("{"), txt.rfind("}")
            out = json.loads(txt[s:e + 1])
            frac = min(0.5, max(0.1, float(out.get("slowdown"))))
            self.ctx.journal("formation_planner_decision", gap_event=ev.get("seq"), slowdown=frac, why=out.get("why"))
            return frac
        except Exception as ex:
            self.ctx.fallback("FORM-SLOW", f"{self.name}", f"planner slowdown call failed ({type(ex).__name__}); pack default")
            return dflt
